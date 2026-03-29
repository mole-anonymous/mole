import h5py
import numpy as np
import subprocess, sys
import os
import traceback

from egsmole.utils.localize_utils import localize
from pyscf import gto, lib, scf
has_gpu4pyscf = False
try: 
    from gpu4pyscf import mp
    from gpu4pyscf.cc import ccsd_incore as cc
    has_gpu4pyscf = True
except ImportError:
    from pyscf import mp, cc
    print('gpu4pyscf not found, proceeding with regular pyscf.')
    pass

from tqdm import tqdm
from egsmole.utils.typedefs import Molecule
from typing import Union

# MAX_MEM = 1000000  # in MB = 100 GB, gpu4pyscf uses 80%, so we're assuming you have 80GB VRAM if using gpu4pyscf

def to_numpy(x):
    try:
        return x.get() if hasattr(x, "get") else np.asarray(x)
    except Exception:
        return np.asarray(x)

def calculate_ccsd_dump(xyz, basis, out_file, MAX_MEM=1000000,
                        dummy_cc_data=False):
    """
    Perform MP2 and CCSD calculations on a molecule defined by its xyz coordinates.
    args:
        xyz: str, coordinates of the molecule in xyz format (in Angstroms!!!!!!!)
        out_file: str, path to the output file (chkfile)
        basis: str, basis set to use for the calculations
        MAX_MEM: int, maximum memory to use for the calculations (default: 64000)
    """
    tqdm.write(f"{out_file} started")

    try:
        with h5py.File(out_file, "r+") as f:
            if "mp2/MP2/t2" in f and "ccsd/t2" in f and "ccsd/t1" in f:
                tqdm.write("file already ran before")
                tqdm.write(f"{out_file} finished")
                return
    except:
        pass

    try:
        mol = gto.M(atom=xyz, basis=basis, spin=0, symmetry=False)
        mf = scf.RHF(mol)
        if has_gpu4pyscf:
            mf = mf.to_gpu()
        mf.run(verbose=0, chkfile=out_file)
    except Exception as e:
        tqdm.write(f"{out_file} failed: {e}")
        tqdm.write("error in RHF")
        return

    try:
        mpsolver = mp.MP2(mf)
        mpsolver.run(verbose=0)
        mp2 = {"MP2": {"e_corr": mpsolver.e_corr, "t2": mpsolver.t2}}
        if has_gpu4pyscf:
            mp2["MP2"]["t2"] = to_numpy(mp2["MP2"]["t2"])
        lib.chkfile.save(out_file, "mp2", mp2)
    except Exception as e:
        tqdm.write(f"{out_file} failed: {e}")
        tqdm.write("error in MP2")
        traceback.print_exc()
        pass

    try:
        if dummy_cc_data:
            nocc = mol.nelectron // 2
            nvir = mol.nao - nocc
            # save dummy data to speed up testing
            ccsd_block = {
                "e_corr": -0.1,
                "t1": np.zeros((nocc, nvir)),
                "t2": np.zeros((nocc, nocc, nvir, nvir)),
                "niter": 1,
            }
            lib.chkfile.save(out_file, "ccsd", ccsd_block)
            tqdm.write(f"{out_file} finished with dummy CCSD data")
            return

        mycc = cc.CCSD(mf)

        # these are good for running larger molecules (e.g. pubchem big boys)
        # mycc.diis_space = 1
        # mycc.diis_start_cycle = 50
        # these are good for running smaller molecules (e.g. QM7, etc.)
        mycc.diis_space = 6
        mycc.diis_start_cycle = 0
        mycc.max_cycle = 50
        mycc.max_memory = MAX_MEM      
        mycc.verbose = 0
        # mycc.diis=None
        mycc.kernel()

        if has_gpu4pyscf:
            t1 = to_numpy(mycc.t1)
            t2 = to_numpy(mycc.t2)
        else:
            t1 = mycc.t1
            t2 = mycc.t2
        e_corr = float(mycc.e_corr)
        niter = int(getattr(mycc, "iter", 0))

        ccsd_block = {
            "e_corr": e_corr,
            "t1": t1,
            "t2": t2,
            "niter": niter,
        }
        lib.chkfile.save(out_file, "ccsd", ccsd_block)

        e_tot = float(mf.e_tot + e_corr)
        tqdm.write(f"{out_file} finished")
    except Exception as e:
        tqdm.write(f"{out_file} failed: {e}")
        tqdm.write("error in CCSD")
        traceback.print_exc()
        pass

def localize_dump(file_name):
    """
    Perform localization on the MO coefficients stored in a checkpoint file.
    args:
        file_name: str, path to the checkpoint file
    """
    try:
        with h5py.File(file_name, "r+") as f:
            if "scf/mo_coeff_loc" in f:
                tqdm.write(file_name + " already localized")
                return
            mol = lib.chkfile.load_mol(file_name)
            rhf = scf.RHF(mol)
            rhf.update_from_chk(file_name)
            mo_coeff = f["scf/mo_coeff"][:]
            mo_occ = f["scf/mo_occ"][:]
            # fock = lib.chkfile.load(f['fock'])
            fock = rhf.get_fock(dm=mo_coeff @ np.diag(mo_occ) @ mo_coeff.T)
            mo_coeff_loc = localize(mol, mo_coeff, fock)
            lib.chkfile.dump(
                chkfile=file_name, key="scf/mo_coeff_loc", value=mo_coeff_loc
            )
            tqdm.write(file_name + " Successfully localized")
    except:
        tqdm.write(file_name + " Failed")
        pass

# wrapper function, to allow for running localization in subprocess
def calculate_ccsd_localize_dump(xyz, basis, out_file, MAX_MEM=1000000, dummy_cc_data=False):
    try:
        if os.path.isfile(out_file):
            with h5py.File(out_file, "r+") as f:
                # skip if all required datasets already present
                required = ("mp2/MP2/t2", "ccsd/t2", "ccsd/t1", "scf/mo_coeff_loc")
                if all(key in f for key in required):
                    return
    except:
        pass

    calculate_ccsd_dump(xyz, basis, out_file, MAX_MEM, dummy_cc_data=dummy_cc_data)
    # in case we are running on GPU, we should kick off CPU work, and keep GPUs running
    if has_gpu4pyscf:
        try:
            cmd = [
            sys.executable,
            "-c",
            "from egsmole.utils.chkfile_utils import localize_dump; import sys as _sys; localize_dump(_sys.argv[1])",
            out_file,
            ]
            # fire-and-forget subprocess so GPU work can continue in parent
            subprocess.Popen(cmd, start_new_session=True)
        except Exception as e:
            tqdm.write(f"Failed to launch localization subprocess: {e}")
            # fallback to in-process call
            localize_dump(out_file)
    else:
        localize_dump(out_file)

def load_mf(chkfile_path: str) -> scf.hf.RHF:
    mol = lib.chkfile.load_mol(chkfile_path)
    mf: scf.hf.RHF = scf.RHF(mol)
    mf.update_from_chk(chkfile_path)
    mf.converged = True
    return mf

### Continue coding here!
def calculate_hf_dump(xyz, basis: str, out_file: str, MAX_MEM=1000000):
    """
    Perform MP2 and CCSD calculations on a molecule defined by its xyz coordinates.
    args:
        xyz: str, coordinates of the molecule in xyz format (in Angstroms!!!!!!!)
        out_file: str, path to the output file (chkfile)
        basis: str, basis set to use for the calculations
        MAX_MEM: int, maximum memory to use for the calculations (default: 64000)
    """

    try:
        mol = gto.M(atom=xyz, basis=basis, spin=0, symmetry=False)
        mf = scf.RHF(mol)
        mf.max_memory = MAX_MEM
        if has_gpu4pyscf:
            mf = mf.to_gpu()
        mf.run(verbose=0, chkfile=out_file)
        return mf
    except Exception as e:
        tqdm.write(f"{out_file} failed: {e}")
        tqdm.write("error in RHF")
        return None


def calculate_hf_and_localize(
    xyz: Union[str, Molecule],
    basis: str,
    out_file: str,
    *,
    localize_flag: bool = True,
    MAX_MEM: int = 1000000,
):
    """Run HF and (optionally) compute localized MO coefficients.

    This is a lightweight alternative to `calculate_all(...)` for workflows that
    only need real HF MOs / embeddings, without MP2/CCSD tensors.

    Returns a dict compatible with the `mf_block` used by `DataHolder.from_blocks`:
        {"mf": mf, "mo_coeff_loc": mo_coeff_loc}
    """

    mf = calculate_hf_dump(xyz, basis=basis, out_file=out_file, MAX_MEM=MAX_MEM)
    if mf is None:
        return None

    mo_coeff_loc = None
    if localize_flag:
        mo_energy = mf.mo_energy  # type: ignore
        if has_gpu4pyscf:
            mo_energy = to_numpy(mo_energy)
        fock = np.diag(mo_energy)  # type: ignore
        mo_coeff_loc = localize(
            mol=mf.mol,
            mo_coeff=to_numpy(mf.mo_coeff),
            fock=fock,
        )
        lib.chkfile.dump(chkfile=out_file, key="scf/mo_coeff_loc", value=mo_coeff_loc)

    return {"mf": mf, "mo_coeff_loc": mo_coeff_loc}


def calculate_mp2(mf: scf.hf.RHF, out_file: str, MAX_MEM=1000000):
    try:
        mpsolver = mp.MP2(mf)
        mpsolver.max_memory = MAX_MEM
        mpsolver.run(verbose=0)
        e_corr = mpsolver.e_corr
        t2 = mpsolver.t2
        if has_gpu4pyscf:
            # TODO: skip to_numpy if we know we're on GPU, to save time on failed GPU->CPU transfers
            t2 = to_numpy(t2)
        mp2_block = {"e_corr": e_corr, "t2": t2}

        return mp2_block
    except Exception as e:
        tqdm.write(f"{out_file} failed: {e}")
        tqdm.write("error in MP2")
        return None



def calculate_ccsd(mf: scf.hf.RHF, out_file: str, MAX_MEM=1000000,
                        cc_settings: dict = None,
                        dummy_cc_data=False):
    """
    Perform MP2 and CCSD calculations on a molecule defined by its xyz coordinates.
    args:
        xyz: str, coordinates of the molecule in xyz format (in Angstroms!!!!!!!)
        out_file: str, path to the output file (chkfile)
        basis: str, basis set to use for the calculations
        MAX_MEM: int, maximum memory to use for the calculations (default: 64000)
    """
    if dummy_cc_data:
        n_occ = mf.mol.nelectron // 2
        nvir = mf.mol.nao - n_occ
        # save dummy data to speed up testing
        ccsd_block = {
            "e_corr": -0.1,
            "t1": np.zeros((n_occ, nvir)),
            "t2": np.zeros((n_occ, n_occ, nvir, nvir)),
            "niter": 1,
        }
        return ccsd_block

    try:
        mycc = cc.CCSD(mf)
        if cc_settings is not None:
            for key, value in cc_settings.items():
                setattr(mycc, key, value)
        else:
            # these are good for running larger molecules (e.g. pubchem big boys)
            # mycc.diis_space = 1
            # mycc.diis_start_cycle = 50
            # these are good for running smaller molecules (e.g. QM7, etc.)
            mycc.diis_space = 6
            mycc.diis_start_cycle = 0
            mycc.max_cycle = 50
            mycc.max_memory = MAX_MEM      
            mycc.verbose = 0
            # mycc.diis=None
        mycc.kernel()

        if has_gpu4pyscf:
            t1 = to_numpy(mycc.t1)
            t2 = to_numpy(mycc.t2)
        else:
            t1 = mycc.t1
            t2 = mycc.t2
        e_corr = float(mycc.e_corr)
        niter = int(getattr(mycc, "iter", 0))

        ccsd_block = {
            "e_corr": e_corr,
            "t1": t1,
            "t2": t2,
            "niter": niter,
        }
        return ccsd_block

    except Exception as e:
        tqdm.write(f"{out_file} failed: {e}")
        tqdm.write("error in CCSD")
        # print traceback for debugging
        traceback.print_exc()
        return None

## Note: the above functions can be called independently if you want to run just HF, or just MP2, etc. 
def calculate_all(
        xyz: Union[str, Molecule], 
        basis: str,
        out_file: str,
        localize_flag: bool = True,
        MAX_MEM=1000000,
        cc_settings=None,
        dummy_cc_data=False,
    ):
    mf = calculate_hf_dump(xyz, basis, out_file, MAX_MEM)
    if mf is None:
        return None, None, None

    # localize
    mo_coeff_loc = None
    if localize_flag:
        mo_energy = mf.mo_energy # type: ignore
        if has_gpu4pyscf:
            mo_energy = to_numpy(mo_energy)
        fock = np.diag(mo_energy) # type: ignore
        mo_coeff_loc = localize(
            mol = mf.mol, 
            mo_coeff = to_numpy(mf.mo_coeff), 
            fock = fock,
        )
        lib.chkfile.dump(
            chkfile=out_file, key="scf/mo_coeff_loc", value=mo_coeff_loc
        )

    mf_block = {"mf": mf, "mo_coeff_loc": mo_coeff_loc}

    # alternatively, one could also parallelize localization by launching a separate subprocess, 
    # if has_gpu4pyscf:
    #     try:
    #         cmd = [
    #         sys.executable,
    #         "-c",
    #         "from egsmole.utils.chkfile_utils import localize_dump; import sys as _sys; localize_dump(_sys.argv[1])",
    #         out_file,
    #         ]
    #         # fire-and-forget subprocess so GPU work can continue in parent
    #         subprocess.Popen(cmd, start_new_session=True)
    #     except Exception as e:
    #         tqdm.write(f"Failed to launch localization subprocess: {e}")
    #         # fallback to in-process call
    #         localize_dump(out_file)
    # else:
    #     localize_dump(out_file)

    mp2_block = calculate_mp2(mf, out_file, MAX_MEM)

    ccsd_block = calculate_ccsd(mf, out_file, MAX_MEM, cc_settings=cc_settings, dummy_cc_data=dummy_cc_data)

    return mf_block, mp2_block, ccsd_block

