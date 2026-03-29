
import torch
import numpy as np

from egsmole.utils.hf_utils import get_transformation_matrices
import einops
from pyscf import scf
from egsmole.utils.typedefs import MOL, OOVV, OVOV, OV
from typing import Union

# ---- Energy helpers ----
def calculate_ccsd_energy(ccsd_t1: OV, ccsd_t2: OOVV, eris_oovv: OVOV) -> torch.Tensor:
    ccsd_t1 = torch.tensor(ccsd_t1, dtype=torch.float64)
    ccsd_t2 = torch.tensor(ccsd_t2, dtype=torch.float64)
    eris_oovv = torch.tensor(eris_oovv, dtype=torch.float64)

    eris_oovv = eris_oovv.permute(
        *range(eris_oovv.ndim - 4), -4, -2, -3, -1
    )  # in physicist notation <ij|ab>

    # implementation adapted from CCSD energy expression
    e = 2 * torch.einsum("...ijab, ...ijab -> ...", ccsd_t2, eris_oovv)
    e -= torch.einsum("...ijab, ...ijba -> ...", ccsd_t2, eris_oovv)
    e += 2 * torch.einsum("...ia, ...jb, ...ijab -> ...", ccsd_t1, ccsd_t1, eris_oovv)
    e -= torch.einsum("...ia, ...jb, ...ijba -> ...", ccsd_t1, ccsd_t1, eris_oovv)

    return e


def calculate_mp2_energy(mp2_t2: OOVV, eris_oovv: OVOV) -> torch.Tensor:
    mp2_t2 = torch.tensor(mp2_t2, dtype=torch.float64)
    eris_oovv = torch.tensor(eris_oovv, dtype=torch.float64)

    # (batch, oc, oc, vi, vi) or (oc, oc, vi, vi)
    return (
        2 * torch.einsum("...iajb, ...ijab -> ...", eris_oovv, mp2_t2)
        - torch.einsum("...ibja, ...ijab -> ...", eris_oovv, mp2_t2)
    ).squeeze()


# wrapper function for frozen core
def calculate_fc_energies(t2_mp2: OOVV, t1: OV, t2: OOVV, integral_2p: OVOV, nfc: Union[int, torch.Tensor]):
    # Ensure nfc is a Python int for slicing
    if isinstance(nfc, torch.Tensor):
        nfc = int(nfc.item())
    else:
        nfc = int(nfc)
    e_mp2_fc = calculate_mp2_energy(
        t2_mp2[nfc :, nfc :], 
        integral_2p[nfc :, :, nfc :],
    )
    e_ccsd_fc = calculate_ccsd_energy(
        t1[nfc :],
        t2[nfc :, nfc :],
        integral_2p[nfc :, :, nfc :],
    )
    return e_mp2_fc, e_ccsd_fc



def transform_t2_tensor(
        mol: MOL, 
        t2: torch.Tensor, 
        C_from: torch.Tensor, 
        C_to: torch.Tensor, 
        n_occ: int, 
        ovlp: torch.Tensor, 
        t1: torch.Tensor | None = None
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Transform a rank-4 doubles amplitude tensor between two MO bases.

    Input shape:  (n_occ, n_occ, n_virt, n_virt)
    Output shape: (n_occ, n_occ, n_virt, n_virt)

    If `t1` is provided (shape `(n_occ, n_virt)`), it will be transformed using
    the same matrices and the function returns a tuple `(t2_out, t1_out)`.

    Returns torch tensors on the device/dtype of `ovlp`.
    """

    if ovlp is None:
        raise ValueError("Overlap matrix `ovlp` must be provided (torch Tensor on correct device/dtype).")

    # Ensure t2 is torch on the same device/dtype as `ovlp`.
    if not isinstance(t2, torch.Tensor):
        t2 = torch.as_tensor(np.asarray(t2), device=ovlp.device, dtype=ovlp.dtype)
 
    U_occ, U_virt = get_transformation_matrices(C_from, C_to, n_occ, ovlp=ovlp)
    tmp = torch.einsum("pi,qj,ijab->pqab", U_occ, U_occ, t2)
    t2_out = torch.einsum("ra,sb,pqab->pqrs", U_virt, U_virt, tmp)

    if t1 is None:
        return t2_out

    # Transform t1 as well (same matrices).
    if not isinstance(t1, torch.Tensor):
        t1 = torch.as_tensor(np.asarray(t1), device=ovlp.device, dtype=ovlp.dtype)
    t1_out = torch.einsum("pi,ia,ra->pr", U_occ, t1, U_virt)
    return t2_out, t1_out


def get_integrals(mol, mo_coeff, n_occ, mo_coeff_localized=None):
    integra2p_ao = mol.intor("int2e")
    # move AO integrals to the same device/dtype as mo_coeff
    integra2p_ao = torch.as_tensor(
        integra2p_ao,
        dtype=mo_coeff.dtype,
        device=mo_coeff.device,
    )
    integral_2p_canonical = torch.einsum(
        "pi,qj,pqrs,rk,sl->ijkl",
        mo_coeff[:, :n_occ],
        mo_coeff[:, n_occ:],
        integra2p_ao,
        mo_coeff[:, :n_occ],
        mo_coeff[:, n_occ:],
    )  # in chemist notation (ia|jb)

    if mo_coeff_localized is not None:
        integral_2p_local = torch.einsum(
            "pi,qj,pqrs,rk,sl->ijkl",
            mo_coeff_localized[:, :n_occ],
            mo_coeff_localized[:, n_occ:],
            integra2p_ao,
            mo_coeff_localized[:, :n_occ],
            mo_coeff_localized[:, n_occ:],
        )
        return integra2p_ao, integral_2p_canonical, integral_2p_local
    else:
        return integra2p_ao, integral_2p_canonical

#TODO: remove and only keep torch version
def xccsd_density(mf: scf.hf.RHF, t1: np.ndarray, t2: np.ndarray, ao_repr: bool = True) -> np.ndarray:
    """
    Compute the CCSD one-particle density matrix blocks (gamma).

    Parameters
    ----------
    mf : pyscf.scf.hf.RHF
        Hartree-Fock object
    t1 : ndarray, shape (nocc, nvir)
        Singles amplitudes t_i^a
    t2 : ndarray, shape (nocc, nocc, nvir, nvir)
        Doubles amplitudes t_ij^ab
    ao_repr : bool
        Whether to return in AO representation

    Returns
    -------
    gamma : ndarray
        xccsd density matrix
    """
    nocc, nvir = t1.shape
    # antisymmetrized doubles amplitudes t^-_ij^ab = 2 t_ij^ab - t_ij^ba
    t2_minus = 2 * t2 - t2.transpose(0, 1, 3, 2)

    # γ_i^a (occupied-virtual)
    gamma_ov = (t1 + np.einsum("ia,ijab->ia", t1, t2_minus, optimize=True))

    # γ_i^k (occupied-occupied)
    gamma_oo = -np.einsum("ijab,kjab->ik", t2, t2_minus, optimize=True)

    # γ_c^a (virtual-virtual)  
    gamma_vv = np.einsum("ijab,ijcb->ac", t2, t2_minus, optimize=True)

    gamma = np.zeros((nocc+nvir, nocc+nvir))
    gamma[:nocc, :nocc] = gamma_oo
    gamma[nocc:, nocc:] = gamma_vv
    gamma[:nocc, nocc:] = gamma_ov
    gamma[nocc:, :nocc] = gamma_ov.T

    gamma += gamma.T

    gamma[:nocc, :nocc] += 2*np.eye(nocc)  # add reference part

    if ao_repr:
        # Transform to AO representation
        gamma = mf.mo_coeff @ gamma @ mf.mo_coeff.T

    return gamma


def xccsd_density_torch(mf: scf.hf.RHF, t1: torch.Tensor, t2: torch.Tensor, ao_repr: bool = True) -> np.ndarray:
    """
    Compute the CCSD one-particle density matrix blocks (gamma).

    Parameters
    ----------
    mf : pyscf.scf.hf.RHF
        Hartree-Fock object
    t1 : ndarray, shape (nocc, nvir)
        Singles amplitudes t_i^a
    t2 : ndarray, shape (nocc, nocc, nvir, nvir)
        Doubles amplitudes t_ij^ab
    ao_repr : bool
        Whether to return in AO representation

    Returns
    -------
    gamma : ndarray
        xccsd density matrix
    """
    nocc, nvir = t1.shape
    # antisymmetrized doubles amplitudes t^-_ij^ab = 2 t_ij^ab - t_ij^ba
    t2_minus = 2 * t2 - einops.rearrange(t2, "i j a b -> i j b a")

    # γ_i^a (occupied-virtual)
    gamma_ov = (t1 + torch.einsum("ia,ijab->ia", t1, t2_minus))

    # γ_i^k (occupied-occupied)
    gamma_oo = -torch.einsum("ijab,kjab->ik", t2, t2_minus)

    # γ_c^a (virtual-virtual)  
    gamma_vv = torch.einsum("ijab,ijcb->ac", t2, t2_minus)

    gamma = torch.zeros((nocc+nvir, nocc+nvir), dtype=t1.dtype, device=t1.device)
    gamma[:nocc, :nocc] = gamma_oo
    gamma[nocc:, nocc:] = gamma_vv
    gamma[:nocc, nocc:] = gamma_ov
    gamma[nocc:, :nocc] = gamma_ov.T

    gamma = gamma + gamma.transpose(0, 1)

    gamma[:nocc, :nocc] += 2*torch.eye(nocc, dtype=t1.dtype, device=t1.device)  # add reference part

    if ao_repr:
        mo_coeff = torch.tensor(mf.mo_coeff, dtype=t1.dtype, device=t1.device)
        # Transform to AO representation
        gamma = mo_coeff @ gamma @ mo_coeff.T

    # move gamma to numpy for returning
    gamma = gamma.cpu().numpy()

    return gamma
