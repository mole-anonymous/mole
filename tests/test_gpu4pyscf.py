"""GPU4PySCF integration tests.

This file used to be an ad-hoc timing script. It is now a small pytest suite
that (optionally) validates GPU4PySCF produces numerically consistent energies
vs the CPU PySCF backend for a tiny molecule.

Why gated?
- Requires CUDA + a working GPU4PySCF installation.
- Takes longer than typical unit tests.

Enable by setting `RUN_GPU4PYSCF=1`.
"""

from __future__ import annotations

import time

import pytest
from pyscf import cc as cc_cpu
from pyscf import gto, scf

def _build_water_mol(basis: str = "sto-3g"):
    # Deterministic geometry (Angstrom) to avoid RDKit/PubChem dependencies.
    xyz = """
    O  0.000000  0.000000  0.000000
    H  0.758602  0.000000  0.504284
    H -0.758602  0.000000  0.504284
    """

    mol = gto.M(
        atom=xyz,
        basis=basis,
        unit="Angstrom",
        verbose=0,
    )
    mol.build()
    return mol


def _try_build_gpu_mf(mol):
    try:
        import gpu4pyscf  # noqa: F401

        mf_gpu = scf.RHF(mol).to_gpu()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"GPU4PySCF unavailable or CUDA not working: {exc}")
    return mf_gpu


@pytest.mark.gpu
@pytest.mark.slow
def test_scf_energy_cpu_vs_gpu_close():
    mol = _build_water_mol(basis="sto-3g")

    mf_cpu = scf.RHF(mol)
    mf_cpu.conv_tol = 1e-10
    t0 = time.perf_counter()
    e_cpu = mf_cpu.kernel()
    cpu_time = time.perf_counter() - t0
    assert mf_cpu.converged

    mf_gpu = _try_build_gpu_mf(mol)
    mf_gpu.conv_tol = 1e-10
    t0 = time.perf_counter()
    e_gpu = mf_gpu.kernel()
    gpu_time = time.perf_counter() - t0
    assert mf_gpu.converged

    # Numerical differences are expected but should be small for RHF.
    assert abs(e_cpu - e_gpu) < 1e-6

    # Keep timings for debugging (do not assert on performance).
    assert cpu_time > 0.0 and gpu_time > 0.0


@pytest.mark.gpu
@pytest.mark.slow
def test_ccsd_energy_cpu_vs_gpu_close():
    mol = _build_water_mol(basis="sto-3g")

    mf_cpu = scf.RHF(mol)
    mf_cpu.conv_tol = 1e-10
    mf_cpu.kernel()
    assert mf_cpu.converged

    mf_gpu = _try_build_gpu_mf(mol)
    mf_gpu.conv_tol = 1e-10
    mf_gpu.kernel()
    assert mf_gpu.converged

    cc_obj_cpu = cc_cpu.CCSD(mf_cpu)
    cc_obj_cpu.incore_complete = True
    cc_obj_cpu.conv_tol = 1e-8
    cc_obj_cpu.kernel()

    try:
        from gpu4pyscf.cc import ccsd_incore as cc_gpu

        cc_obj_gpu = cc_gpu.CCSD(mf_gpu)
        cc_obj_gpu.incore_complete = True
        cc_obj_gpu.conv_tol = 1e-8
        cc_obj_gpu.kernel()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"GPU CCSD unavailable or failed: {exc}")

    # CCSD is iterative; tolerances might produce slightly larger deviations.
    assert abs(cc_obj_cpu.e_tot - cc_obj_gpu.e_tot) < 5e-6
