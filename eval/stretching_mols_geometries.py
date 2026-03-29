import argparse
import os
import tempfile
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from egsmole.utils.eval_utils import run_uhf

from pyscf import gto, scf
from pyscf.geomopt import geometric_solver

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

MAX_MEM = 64000  # in MB
BASIS = "def2-svp"

allowable_test_set_names = {
    "stretching_mol",
    "stretching_mol_ch",
    "stretching_prop",
    "stretching_meth_co",
    "stretching_meth_oh",
    "stretching_meth_ch",
    "dihedral_scan",
}


def parser_helper():
    # set up parser:
    parser = argparse.ArgumentParser(description="Test dataset preparation")
    parser.add_argument(
        "--test_set_name",
        type=str,
        required=True,
        help=f"Name of the test set, either 'all', or one of: {allowable_test_set_names}",
    )
    parser.add_argument(
        "--run_rhf_uhf_analysis",
        action="store_true",
        help="Whether to run UHF with S^2 analysis and print results (optional, can be time-consuming, because CPU-only)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="geometries",
        help="Output directory for XYZ trajectories. Writes <output_dir>/<test_set_name>.xyz. Use '-' to disable writing.",
    )
    args = parser.parse_args()
    return args


@dataclass
class MolTransform:
    """RDKit-backed molecule wrapper for deterministic geometry transforms.

    Internal representation: RDKit Mol with a single conformer.
    Export representation: XYZ string (works with PySCF and file output).
    """

    mol: Chem.Mol

    @staticmethod
    def from_smiles(
        smiles: str,
        *,
        seed: int = 0,
        add_hs: bool = True,
        mmff_opt: bool = True,
    ) -> "MolTransform":
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        if add_hs:
            m = Chem.AddHs(m)

        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        if AllChem.EmbedMolecule(m, params) != 0:
            params.randomSeed = int(seed) + 1
            if AllChem.EmbedMolecule(m, params) != 0:
                raise RuntimeError(f"RDKit embedding failed for SMILES={smiles!r}")

        if mmff_opt:
            try:
                AllChem.MMFFOptimizeMolecule(m, maxIters=500)
            except Exception:
                pass

        return MolTransform(m)

    def copy(self) -> "MolTransform":
        return MolTransform(Chem.Mol(self.mol))

    def _conf(self) -> Chem.Conformer:
        return self.mol.GetConformer()

    def to_xyz(self) -> str:
        return Chem.MolToXYZBlock(self.mol)

    def to_pyscf_geom(self):
        conf = self._conf()
        geom = []
        for i, a in enumerate(self.mol.GetAtoms()):
            p = conf.GetAtomPosition(i)
            geom.append([a.GetSymbol(), [float(p.x), float(p.y), float(p.z)]])
        return geom

    def atom_indices(self, symbol: str) -> list[int]:
        return [a.GetIdx() for a in self.mol.GetAtoms() if a.GetSymbol() == symbol]

    def neighbors(self, idx: int, symbol: Optional[str] = None) -> list[int]:
        out = []
        a = self.mol.GetAtomWithIdx(int(idx))
        for nb in a.GetNeighbors():
            if symbol is None or nb.GetSymbol() == symbol:
                out.append(nb.GetIdx())
        return out

    def atom_and_attached_hs(self, idx: int) -> list[int]:
        return [int(idx)] + [int(h) for h in self.neighbors(int(idx), "H")]

    def find_bond(self, sym_a: str, sym_b: str) -> tuple[int, int]:
        for b in self.mol.GetBonds():
            i = b.GetBeginAtomIdx()
            j = b.GetEndAtomIdx()
            si = self.mol.GetAtomWithIdx(i).GetSymbol()
            sj = self.mol.GetAtomWithIdx(j).GetSymbol()
            if (si, sj) == (sym_a, sym_b) or (si, sj) == (sym_b, sym_a):
                return int(i), int(j)
        raise ValueError(f"No bond found for {sym_a}-{sym_b}")

    def get_bond_length(self, i: int, j: int) -> float:
        return float(rdMolTransforms.GetBondLength(self._conf(), int(i), int(j)))

    def set_dihedral_deg(
        self, i: int, j: int, k: int, l: int, angle_deg: float
    ) -> "MolTransform":
        rdMolTransforms.SetDihedralDeg(
            self._conf(), int(i), int(j), int(k), int(l), float(angle_deg)
        )
        return self

    def _translate_atoms(self, atom_indices: Iterable[int], delta: np.ndarray) -> None:
        conf = self._conf()
        for idx in atom_indices:
            p = conf.GetAtomPosition(int(idx))
            conf.SetAtomPosition(
                int(idx),
                (float(p.x + delta[0]), float(p.y + delta[1]), float(p.z + delta[2])),
            )

    def set_bond_length_translate(
        self,
        *,
        anchor_idx: int,
        moving_idx: int,
        target_length: float,
        group_indices: Optional[list[int]] = None,
    ) -> "MolTransform":
        """Set distance(anchor, moving) by translating a group rigidly.

        This avoids leaving attached hydrogens behind when stretching heavy-atom bonds.
        """

        conf = self._conf()
        A = conf.GetAtomPosition(int(anchor_idx))
        B = conf.GetAtomPosition(int(moving_idx))
        v = np.array([B.x - A.x, B.y - A.y, B.z - A.z], dtype=float)
        n = float(np.linalg.norm(v))
        if n == 0.0:
            return self
        new_v = v * (float(target_length) / n)
        delta = new_v - v
        if group_indices is None:
            group_indices = [int(moving_idx)]
        self._translate_atoms(group_indices, delta)
        return self

    def pyscf_constrained_optimize(
        self,
        *,
        basis: str,
        functional: str,
        constraints_lines: Optional[list[str]] = None,
        density_fit: bool = False,
        try_gpu: bool = True,
    ) -> str:
        """Constrained optimization via geomeTRIC (TRIC) through PySCF.

        Returns an optimized XYZ string.
        """

        mol_pyscf = gto.Mole()
        mol_pyscf.atom = self.to_pyscf_geom()
        mol_pyscf.basis = basis
        mol_pyscf.symmetry = False
        mol_pyscf.spin = 0
        mol_pyscf.build()

        if functional.lower() == "hf":
            mf = scf.RHF(mol_pyscf)
        else:
            mf = scf.RKS(mol_pyscf)
            mf.xc = functional

        if density_fit:
            mf = mf.density_fit(auxbasis=f"{basis}-jkfit")

        if try_gpu:
            try:
                mf = mf.to_gpu()
            except Exception:
                pass

        mf.verbose = 0
        mf.conv_tol = 1e-8
        mf.max_memory = MAX_MEM

        tmp_path = None
        try:
            if constraints_lines:
                with tempfile.NamedTemporaryFile(
                    mode="w", delete=False, suffix="_constraints.txt"
                ) as tf:
                    tf.write("$set\n")
                    for line in constraints_lines:
                        tf.write(line.rstrip() + "\n")
                    tmp_path = tf.name

            new_mol = geometric_solver.optimize(mf, constraints=tmp_path)
            return new_mol.tostring(format="xyz")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)


def run_rhf_uhf(xyz: str, basis: str = BASIS):
    mol = gto.M()
    mol.fromstring(xyz, format="xyz")
    mol.basis = basis
    mol.symmetry = False
    mol.spin = 0
    mol.charge = 0
    mol.build()

    mf = scf.RHF(mol)
    mf.verbose = 0
    mf.max_memory = MAX_MEM
    mf.kernel()
    e_rhf = mf.e_tot
    e_uhf, ssquared = run_uhf(mol)
    return e_rhf, e_uhf, ssquared


def run_hf_uhf_for_stretching_mols(
    xyz_list: list[str], grid: list[float], grid_name: str = "grid"
):
    df = pd.DataFrame(columns=[grid_name, "e_rhf", "e_uhf", "s_squared"])
    for i, xyz in enumerate(tqdm(xyz_list, desc="Processing molecules", unit=" mol")):
        e_rhf, e_uhf, ssquared = run_rhf_uhf(xyz, BASIS)
        df.loc[len(df)] = [float(grid[i]), float(e_rhf), float(e_uhf), float(ssquared)]
    return df


def write_xyz(xyz_list: list[str], output_path: str):
    with open(output_path, "w") as f:
        for xyz in xyz_list:
            f.write(xyz.rstrip() + "\n")


def plot_rhf_uhf_analysis(
    df: pd.DataFrame, output_xyz_path: str, *, grid_name: str, title: str
) -> str:
    """Plot RHF/UHF energies and <S^2> vs grid and save next to the XYZ file.

    Returns the plot path.
    """

    plot_path = os.path.splitext(output_xyz_path)[0] + "_rhf_uhf.png"

    x = df[grid_name].astype(float).to_numpy()
    e_rhf = df["e_rhf"].astype(float).to_numpy()
    e_uhf = df["e_uhf"].astype(float).to_numpy()
    s2 = df["s_squared"].astype(float).to_numpy()

    # Use relative energies for readability
    e_rhf_rel = (e_rhf - float(np.min(e_rhf))) * 627.509
    e_uhf_rel = (e_uhf - float(np.min(e_uhf))) * 627.509

    fig, (ax_e, ax_s2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)
    fig.suptitle(title)

    ax_e.plot(x, e_rhf_rel, "-o", label="RHF (rel)")
    ax_e.plot(x, e_uhf_rel, "-o", label="UHF (rel)")
    ax_e.set_ylabel("Energy (kcal/mol, relative)")
    ax_e.grid(True, alpha=0.25)
    ax_e.legend()

    ax_s2.plot(x, s2, "-o", label=r"$\langle S^2 \rangle$")
    ax_s2.set_xlabel(grid_name)
    ax_s2.set_ylabel(r"$\langle S^2 \rangle$")
    ax_s2.grid(True, alpha=0.25)
    ax_s2.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    return plot_path


## generators below:
def make_stretching_mols() -> dict[str, list[str] | list[float]]:
    base = MolTransform.from_smiles("CC", seed=0, mmff_opt=True)
    c0, c1 = base.atom_indices("C")[:2]
    baseline = base.get_bond_length(c0, c1)
    deltas = np.linspace(-0.5, 1.0, 16)
    grid = [float(baseline + d) for d in deltas]

    moving_group = base.atom_and_attached_hs(c1)
    frames = []
    for L in grid:
        m = base.copy().set_bond_length_translate(
            anchor_idx=c0,
            moving_idx=c1,
            target_length=L,
            group_indices=moving_group,
        )
        frames.append(m.to_xyz())
    return {"grid_name": "bond_length", "grid": grid, "xyz": frames}


def make_stretching_mols_ch() -> dict[str, list[str] | list[float]]:
    base = MolTransform.from_smiles("CC", seed=0, mmff_opt=True)
    c0 = base.atom_indices("C")[0]
    h0 = base.neighbors(c0, "H")[0]
    baseline = base.get_bond_length(c0, h0)
    deltas = np.linspace(-0.2, 0.8, 11)
    grid = [float(baseline + d) for d in deltas]

    frames = []
    for L in grid:
        m = base.copy().set_bond_length_translate(
            anchor_idx=c0, moving_idx=h0, target_length=L
        )
        frames.append(m.to_xyz())
    return {"grid_name": "bond_length", "grid": grid, "xyz": frames}


def make_stretching_prop() -> dict[str, list[str] | list[float]]:
    base = MolTransform.from_smiles("CCC", seed=0, mmff_opt=True)
    carbons = base.atom_indices("C")
    if len(carbons) < 3:
        raise RuntimeError(
            "Unexpected propane atom indexing; expected at least 3 carbons"
        )

    # Stretch a terminal C-C bond: pick carbon 0-1 by heavy-atom order.
    c0, c1 = int(carbons[0]), int(carbons[1])
    baseline = base.get_bond_length(c0, c1)
    deltas = np.linspace(-0.5, 1.0, 11)
    grid = [float(baseline + d) for d in deltas]

    moving_group = base.atom_and_attached_hs(c0)
    frames = []
    for L in grid:
        m = base.copy().set_bond_length_translate(
            anchor_idx=c1,
            moving_idx=c0,
            target_length=L,
            group_indices=moving_group,
        )
        frames.append(m.to_xyz())

    return {"grid_name": "bond_length", "grid": grid, "xyz": frames}


def _methanol_indices(m: MolTransform) -> tuple[int, int, int, int]:
    o_idx, c_idx = m.find_bond("O", "C")
    # Ensure consistent naming: O is oxygen, C is carbon
    if m.mol.GetAtomWithIdx(o_idx).GetSymbol() != "O":
        o_idx, c_idx = c_idx, o_idx

    ho = m.neighbors(o_idx, "H")
    if len(ho) != 1:
        raise RuntimeError("Expected methanol oxygen to have exactly one hydrogen")
    ho_idx = int(ho[0])

    ch = m.neighbors(c_idx, "H")
    if len(ch) < 1:
        raise RuntimeError("Expected methanol carbon to have at least one hydrogen")
    hc_idx = int(ch[0])

    return int(o_idx), int(c_idx), ho_idx, hc_idx


def make_stretching_meth_co() -> dict[str, list[str] | list[float]]:
    base = MolTransform.from_smiles("CO", seed=0, mmff_opt=True)
    o_idx, c_idx, ho_idx, _hc_idx = _methanol_indices(base)

    baseline = base.get_bond_length(o_idx, c_idx)
    deltas = np.linspace(-0.5, 1.0, 16)
    grid = [float(baseline + d) for d in deltas]

    moving_group = [o_idx, ho_idx]
    frames = []
    for L in grid:
        m = base.copy().set_bond_length_translate(
            anchor_idx=c_idx,
            moving_idx=o_idx,
            target_length=L,
            group_indices=moving_group,
        )
        frames.append(m.to_xyz())
    return {"grid_name": "bond_length", "grid": grid, "xyz": frames}


def make_stretching_meth_oh() -> dict[str, list[str] | list[float]]:
    base = MolTransform.from_smiles("CO", seed=0, mmff_opt=True)
    o_idx, _c_idx, ho_idx, _hc_idx = _methanol_indices(base)

    baseline = base.get_bond_length(o_idx, ho_idx)
    deltas = np.linspace(-0.2, 0.8, 11)
    grid = [float(baseline + d) for d in deltas]

    frames = []
    for L in grid:
        m = base.copy().set_bond_length_translate(
            anchor_idx=o_idx, moving_idx=ho_idx, target_length=L
        )
        frames.append(m.to_xyz())
    return {"grid_name": "bond_length", "grid": grid, "xyz": frames}


def make_stretching_meth_ch() -> dict[str, list[str] | list[float]]:
    base = MolTransform.from_smiles("CO", seed=0, mmff_opt=True)
    _o_idx, c_idx, _ho_idx, hc_idx = _methanol_indices(base)

    baseline = base.get_bond_length(c_idx, hc_idx)
    deltas = np.linspace(-0.2, 0.8, 11)
    grid = [float(baseline + d) for d in deltas]

    frames = []
    for L in grid:
        m = base.copy().set_bond_length_translate(
            anchor_idx=c_idx, moving_idx=hc_idx, target_length=L
        )
        frames.append(m.to_xyz())
    return {"grid_name": "bond_length", "grid": grid, "xyz": frames}


def make_dihedral_scan() -> dict[str, list[str] | list[float]]:
    # Keeping these here makes it easy to experiment; feel free to expose via CLI later.
    # default
    basis = "def2-svp"
    functional = "b3lyp-d4"

    # # for quick testing:
    # basis = "sto-3g"
    # functional = "hf"
    angles = [float(a) for a in np.arange(-180, 181, 10)]

    base = MolTransform.from_smiles("CCCC", seed=0, mmff_opt=True)
    frames: list[str] = []

    for ang in tqdm(angles, desc="Dihedral scan", unit="pt"):
        m = base.copy().set_dihedral_deg(0, 1, 2, 3, ang)

        # Constrained opt to keep the dihedral fixed.
        xyz_opt = m.pyscf_constrained_optimize(
            basis=basis,
            functional=functional,
            constraints_lines=[
                f"dihedral 1 2 3 4 {ang}"
            ],  # geomeTRIC uses 1-based indices
            density_fit=False,
            try_gpu=True,
        )
        frames.append(xyz_opt)

    return {"grid_name": "dihedral_deg", "grid": angles, "xyz": frames}


def main():
    """Generate the requested stretching/scan test set, optionally run RHF/UHF analysis, and write outputs."""
    args = parser_helper()
    test_set_name = args.test_set_name
    all_mode = test_set_name == "all"
    if test_set_name not in allowable_test_set_names and not all_mode:
        raise ValueError(
            f"Invalid test set name: {test_set_name}. Allowed values are: {sorted(allowable_test_set_names)} or 'all'"
        )

    generators = {
        "stretching_mol": make_stretching_mols,
        "stretching_mol_ch": make_stretching_mols_ch,
        "stretching_prop": make_stretching_prop,
        "stretching_meth_co": make_stretching_meth_co,
        "stretching_meth_oh": make_stretching_meth_oh,
        "stretching_meth_ch": make_stretching_meth_ch,
        "dihedral_scan": make_dihedral_scan,
    }

    def run_one(name: str):
        data = generators[name]()
        df = None

        if args.run_rhf_uhf_analysis:
            df = run_hf_uhf_for_stretching_mols(
                data["xyz"],
                data["grid"],
                grid_name=data.get("grid_name", "grid"),
            )
            print(f"\n=== {name} ===")
            print(df)

        if args.output_dir == "-":
            output_path = None
        else:
            os.makedirs(args.output_dir, exist_ok=True)
            output_path = os.path.join(args.output_dir, name + ".xyz")
            write_xyz(data["xyz"], output_path)

        if args.run_rhf_uhf_analysis and output_path is not None and df is not None:
            plot_rhf_uhf_analysis(
                df,
                output_path,
                grid_name=data.get("grid_name", "grid"),
                title=name,
            )

    if all_mode:
        for name in sorted(generators.keys()):
            run_one(name)
    else:
        run_one(test_set_name)


if __name__ == "__main__":
    main()
