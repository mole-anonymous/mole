"""Real-data symmetry tests.

These tests replace the old hydra-runner symmetry checker by using the *current*
model stack plus real HF-derived MO embeddings computed on-the-fly.

We intentionally avoid MP2/CCSD tensor generation here (too large/slow for unit
tests). The model only needs `t1_ccsd` for shape inference; we supply zeros with
the correct shape.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from e3nn import o3
from hydra.utils import instantiate
from omegaconf import OmegaConf
import numpy as np
from scipy.linalg import sqrtm

from egsmole.utils import hf_utils
from egsmole.utils.chkfile_utils import calculate_hf_and_localize
from egsmole.utils.data_utils import get_geo_data
from egsmole.utils.hf_utils import element_to_index


def _load_xyz_frames_with_names(path: Path):
    """Load an XYZ trajectory but keep the comment-line as a frame name."""
    frames: list[tuple[str, list[tuple[str, list[float]]]]] = []
    with open(path) as f:
        frame_idx = 0
        while True:
            header = f.readline()
            if not header:
                break
            header = header.strip()
            if not header:
                continue

            num_atoms = int(header.split()[0])
            comment = f.readline()
            name = (comment or "").strip() or f"frame_{frame_idx}"

            mol = []
            for _ in range(num_atoms):
                line = f.readline()
                if not line:
                    raise ValueError("Unexpected EOF while reading XYZ atom lines")
                parts = line.strip().split()
                if len(parts) < 4:
                    raise ValueError(f"Invalid atom line (need symbol x y z): {line!r}")
                sym = parts[0]
                x, y, z = map(float, parts[1:4])
                mol.append((sym, [x, y, z]))

            frames.append((name, mol))
            frame_idx += 1

    return frames


def _mf_to_embeddings(
    *,
    mf_block: dict,
    basis_set: str,
    up_to_element: str,
    compute_localized: bool,
    compute_orthogonal: bool,
    mo_type: str,
    dtype: torch.dtype,
    device: torch.device,
):
    mf = mf_block["mf"]
    mol = mf.mol

    coords = mol.atom_coords(unit="Angstrom")
    atom_positions = torch.tensor(coords, dtype=dtype, device=device)
    atom_type = torch.tensor(
        [hf_utils.SYMBOL_TO_Z[mol.atom_symbol(i)] for i in range(mol.natm)],
        dtype=torch.long,
        device=device,
    )

    max_n_per_l = hf_utils.get_max_n_per_l_for_basis(basis_set, up_to_element=up_to_element)
    atom_type_embedding_per_atom, irrep_string_per_atom = hf_utils.mos_to_irrep_strings(mol)

    mo_coeff = torch.tensor(mf.mo_coeff, dtype=dtype, device=device)

    ovlp_t = None
    s_half_t = None
    if compute_localized or compute_orthogonal:
        ovlp = mol.intor_symmetric("int1e_ovlp")
        ovlp_t = torch.tensor(ovlp, dtype=dtype, device=device)

    if compute_orthogonal:
        s_half = np.real(sqrtm(ovlp))
        s_half_t = torch.tensor(s_half, dtype=dtype, device=device)

    mo_coeff_loc = None
    if compute_localized:
        if mf_block.get("mo_coeff_loc") is None:
            raise RuntimeError("Requested localized MOs but mo_coeff_loc is missing.")
        mo_coeff_loc = torch.tensor(mf_block["mo_coeff_loc"], dtype=dtype, device=device)

    # Choose which coefficient matrix to embed.
    if mo_type == "canonical_original":
        coeff_to_embed = mo_coeff
    elif mo_type == "canonical_orthogonal":
        if not compute_orthogonal:
            raise RuntimeError("mo_type=canonical_orthogonal requires compute_orthogonal=True")
        coeff_to_embed = s_half_t @ mo_coeff
    elif mo_type == "localized_original":
        if not compute_localized:
            raise RuntimeError("mo_type=localized_original requires compute_localized=True")
        coeff_to_embed = mo_coeff_loc
    elif mo_type == "localized_orthogonal":
        if not (compute_localized and compute_orthogonal):
            raise RuntimeError(
                "mo_type=localized_orthogonal requires compute_localized=True and compute_orthogonal=True"
            )
        coeff_to_embed = s_half_t @ mo_coeff_loc
    else:
        raise ValueError(f"Unknown mo_type: {mo_type}")

    mo_embeddings, _, _, _ = hf_utils.embed_mos_on_atoms(
        coeff_to_embed,
        max_n_per_l,
        irrep_string_per_atom,
        atom_type_embedding_per_atom,
    )
    mo_embeddings = torch.as_tensor(mo_embeddings, dtype=dtype, device=device)

    # Infer occ/vir from HF.
    n_occ = int(mol.nelectron // 2)
    n_mo = int(mo_embeddings.shape[0])
    n_vir = int(n_mo - n_occ)

    return atom_positions, atom_type, mo_embeddings, n_occ, n_vir


def _build_batch(
    *,
    atom_positions: torch.Tensor,
    atom_type: torch.Tensor,
    mo_embeddings: torch.Tensor,
    n_occ: int,
    n_vir: int,
    max_radius: float,
    max_n_neighbors: int,
    dtype: torch.dtype,
    device: torch.device,
):
    n_mo = int(mo_embeddings.shape[0])
    geo_data, _smooth = get_geo_data(
        atom_positions.to("cpu"),
        atom_type.to("cpu"),
        element_to_index,
        n_mo,
        max_radius,
        max_n_neighbors,
    )

    batch = {
        "mo_embeddings": mo_embeddings[None].to(device=device, dtype=dtype),
        "geo_data": geo_data.to(device),
        "t1_ccsd": torch.zeros((1, n_occ, n_vir), dtype=dtype, device=device),
        "atom_positions": atom_positions.to(device),
        "atom_type": atom_type.to(device),
    }
    return batch


def _rotate_features_mul_ir(feats: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    # feats: (..., dim)
    return feats @ D.T.to(feats.device)


@pytest.fixture(scope="module")
def model_cpu():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "model" / "fully_sign_equivariant_tiny.yaml"
    cfg = OmegaConf.load(cfg_path)

    # Normalize basis-set spelling to match dataprep + HF utils.
    cfg = OmegaConf.merge(
        cfg,
        {
            "basis_set": "def2-svp",
            "up_to_element": "S",
            "t2_readout_cfg": {"pair_to_quadruple_feature_module_cfg": {"use_chunk": False}},
        },
    )

    model_ctor = instantiate(cfg)
    model = model_ctor(avg_num_neighbors=5)
    model.eval()
    return model


@pytest.fixture(scope="module")
def real_samples(tmp_path_factory):
    # Compute HF-derived embeddings once per module; reused across tests.
    pyscf = pytest.importorskip("pyscf")
    _ = pyscf  # keep linter quiet

    ethanol_xyz = Path(__file__).resolve().parents[0] / "fixtures" / "symmetry_ethanol.xyz"
    small_xyz = Path(__file__).resolve().parents[0] / "fixtures" / "symmetry_molecules.xyz"

    ethanol_frames = _load_xyz_frames_with_names(ethanol_xyz)
    small_frames = _load_xyz_frames_with_names(small_xyz)

    basis_set = "def2-svp"
    up_to_element = "S"

    # Use CPU for repeatability; the model test itself is CPU.
    device = torch.device("cpu")
    dtype = torch.float32

    out_dir = tmp_path_factory.mktemp("symmetry_chk")

    def _compute_sample(*, name: str, mol, localize_flag: bool, mo_type: str, idx: int):
        chkfile = str(out_dir / f"mol_{idx}_{name}.chk")
        mf_block = calculate_hf_and_localize(
            mol,
            basis=basis_set,
            out_file=chkfile,
            localize_flag=localize_flag,
            MAX_MEM=8000,
        )
        if mf_block is None:
            raise RuntimeError(f"HF failed for frame {idx} ({name})")

        atom_positions, atom_type, mo_embeddings, n_occ, n_vir = _mf_to_embeddings(
            mf_block=mf_block,
            basis_set=basis_set,
            up_to_element=up_to_element,
            compute_localized=localize_flag,
            compute_orthogonal=True,
            mo_type=mo_type,
            dtype=dtype,
            device=device,
        )
        return {
            "name": name,
            "atom_positions": atom_positions,
            "atom_type": atom_type,
            "mo_embeddings": mo_embeddings,
            "n_occ": n_occ,
            "n_vir": n_vir,
        }

    # Ethanol: keep the localized+orthogonal workflow (matches the original intent).
    ethanol = {
        name: _compute_sample(name=name, mol=mol, localize_flag=True, mo_type="localized_orthogonal", idx=i)
        for i, (name, mol) in enumerate(ethanol_frames)
    }

    # Small molecules: use canonical orthogonal MOs (real HF data, cheaper & avoids localization edge-cases).
    small = [
        _compute_sample(name=name, mol=mol, localize_flag=False, mo_type="canonical_orthogonal", idx=100 + i)
        for i, (name, mol) in enumerate(small_frames)
    ]

    return {"ethanol": ethanol, "small": small}


@pytest.fixture(params=["He", "H2", "H2O", "CO2", "LiH", "H4", "Ethanol"], scope="module")
def symmetry_sample(request, real_samples):
    name = request.param
    if name == "Ethanol":
        return real_samples["ethanol"]["Ethanol"]

    for sample in real_samples["small"]:
        if sample["name"] == name:
            return sample
    raise RuntimeError(f"Missing sample {name!r} in fixtures")


def test_rotation_invariance(model_cpu, symmetry_sample):
    sample = symmetry_sample
    device = torch.device("cpu")
    dtype = torch.float32

    batch = _build_batch(
        atom_positions=sample["atom_positions"],
        atom_type=sample["atom_type"],
        mo_embeddings=sample["mo_embeddings"],
        n_occ=sample["n_occ"],
        n_vir=sample["n_vir"],
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )

    with torch.no_grad():
        t1, t2 = model_cpu(batch)

    R = o3.rand_matrix()
    D_in = model_cpu.irreps_input.D_from_matrix(R).to(dtype)

    rotated_pos = sample["atom_positions"] @ R.T.to(sample["atom_positions"].dtype)
    rotated_mo = _rotate_features_mul_ir(sample["mo_embeddings"], D_in)

    batch_rot = _build_batch(
        atom_positions=rotated_pos,
        atom_type=sample["atom_type"],
        mo_embeddings=rotated_mo,
        n_occ=sample["n_occ"],
        n_vir=sample["n_vir"],
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )

    with torch.no_grad():
        t1_r, t2_r = model_cpu(batch_rot)

    assert torch.allclose(t1, t1_r, rtol=1e-4, atol=2e-3)
    assert torch.allclose(t2, t2_r, rtol=1e-4, atol=2e-3)


def test_atom_permutation_invariance(model_cpu, real_samples):
    sample = real_samples["ethanol"]["Ethanol"]
    device = torch.device("cpu")
    dtype = torch.float32

    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(sample["atom_positions"].shape[0], generator=gen)

    batch = _build_batch(
        atom_positions=sample["atom_positions"],
        atom_type=sample["atom_type"],
        mo_embeddings=sample["mo_embeddings"],
        n_occ=sample["n_occ"],
        n_vir=sample["n_vir"],
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )

    permuted_pos = sample["atom_positions"][perm]
    permuted_type = sample["atom_type"][perm]
    permuted_mo = sample["mo_embeddings"][:, perm]

    batch_p = _build_batch(
        atom_positions=permuted_pos,
        atom_type=permuted_type,
        mo_embeddings=permuted_mo,
        n_occ=sample["n_occ"],
        n_vir=sample["n_vir"],
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )

    with torch.no_grad():
        t1, t2 = model_cpu(batch)
        t1_p, t2_p = model_cpu(batch_p)

    assert torch.allclose(t1, t1_p, rtol=1e-4, atol=2e-3)
    assert torch.allclose(t2, t2_p, rtol=1e-4, atol=2e-3)


def test_mo_sign_equivariance(model_cpu, real_samples):
    sample = real_samples["ethanol"]["Ethanol"]
    device = torch.device("cpu")
    dtype = torch.float32

    gen = torch.Generator().manual_seed(0)
    n_mo = sample["mo_embeddings"].shape[0]
    n_occ = sample["n_occ"]
    n_vir = sample["n_vir"]

    s_occ = (torch.randint(0, 2, (n_occ,), generator=gen, dtype=torch.int64) * 2 - 1).to(dtype)
    s_vir = (torch.randint(0, 2, (n_vir,), generator=gen, dtype=torch.int64) * 2 - 1).to(dtype)
    s = torch.cat([s_occ, s_vir], dim=0)

    flipped_mo = sample["mo_embeddings"] * s[:, None, None]

    batch = _build_batch(
        atom_positions=sample["atom_positions"],
        atom_type=sample["atom_type"],
        mo_embeddings=sample["mo_embeddings"],
        n_occ=n_occ,
        n_vir=n_vir,
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )
    batch_f = _build_batch(
        atom_positions=sample["atom_positions"],
        atom_type=sample["atom_type"],
        mo_embeddings=flipped_mo,
        n_occ=n_occ,
        n_vir=n_vir,
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )

    with torch.no_grad():
        t1, t2 = model_cpu(batch)
        t1_f, t2_f = model_cpu(batch_f)

    expected_t1 = t1 * (s_occ[None, :, None] * s_vir[None, None, :])
    expected_t2 = t2
    # t2: (b, oc, oc, vir, vir)
    expected_t2 = expected_t2 * (s_occ[None, :, None, None, None] * s_occ[None, None, :, None, None])
    expected_t2 = expected_t2 * (s_vir[None, None, None, :, None] * s_vir[None, None, None, None, :])

    assert torch.allclose(t1_f, expected_t1, rtol=1e-4, atol=2e-3)
    assert torch.allclose(t2_f, expected_t2, rtol=1e-4, atol=2e-3)


def test_size_extensivity_summary(model_cpu, real_samples):
    # Compare ethanol vs far-separated (two-ethanol) system using a permutation-robust summary.
    mono = real_samples["ethanol"]["Ethanol"]
    dimer = real_samples["ethanol"]["Ethanol_far (two ethanols separated)"]

    device = torch.device("cpu")
    dtype = torch.float32

    batch_m = _build_batch(
        atom_positions=mono["atom_positions"],
        atom_type=mono["atom_type"],
        mo_embeddings=mono["mo_embeddings"],
        n_occ=mono["n_occ"],
        n_vir=mono["n_vir"],
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )
    batch_d = _build_batch(
        atom_positions=dimer["atom_positions"],
        atom_type=dimer["atom_type"],
        mo_embeddings=dimer["mo_embeddings"],
        n_occ=dimer["n_occ"],
        n_vir=dimer["n_vir"],
        max_radius=model_cpu.max_radius,
        max_n_neighbors=32,
        dtype=dtype,
        device=device,
    )

    with torch.no_grad():
        _t1_m, t2_m = model_cpu(batch_m)
        _t1_d, t2_d = model_cpu(batch_d)

    # Use total |t2| sum as a coarse extensive proxy.
    s_m = torch.abs(t2_m).sum()
    s_d = torch.abs(t2_d).sum()

    # Allow a fairly loose tolerance: real HF MOs for far-separated systems may not be perfectly block-diagonal.
    assert torch.isfinite(s_m)
    assert torch.isfinite(s_d)
    assert s_d == pytest.approx(2.0 * float(s_m), rel=0.25)
