"""Plot MP2, ML, and CC densities plus their differences on a 2x3 grid.

Layout (rows x cols):
  Row 1: MP2, ML, CC densities
  Row 2: MP2-CC, ML-CC, CC (reference)

Run from anywhere (needs `egsmole` conda env):
    conda run -n egsmole python eval/electron_density/plot_density_grid.py
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pyvista as pv
from pyscf import gto

ANG_TO_BOHR = 1.8897259886
# Covalent radii (Angstrom) for simple distance-based bonding
COVALENT_RADII = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "S": 1.05,
}
# Simple element colors (RGB 0-1)
ELEMENT_COLORS = {
    "H": (0.9, 0.9, 0.9),
    "C": (0.2, 0.2, 0.2),
    "N": (0.1, 0.3, 0.9),
    "O": (0.9, 0.1, 0.1),
    "F": (0.3, 0.8, 0.3),
    "S": (0.9, 0.8, 0.1),
}


def load_xyz(path: Path):
    raw = np.load(path, allow_pickle=True)
    text = str(raw.item())
    symbols, coords = [], []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        sym = parts[0]
        try:
            x, y, z = map(float, parts[1:4])
        except ValueError:
            continue
        symbols.append(sym)
        coords.append([x, y, z])
    if not coords:
        raise ValueError("No coordinates parsed from xyz file.")
    return symbols, np.asarray(coords, dtype=float)


def build_molecule(symbols, coords_bohr):
    mol = gto.Mole()
    mol.atom = [(s, tuple(c)) for s, c in zip(symbols, coords_bohr)]
    mol.basis = "def2-svp"
    mol.unit = "Bohr"
    mol.build()
    return mol


def build_grid(mol: gto.Mole, spacing: float = 0.01, margin: float = 1.0):
    mins = mol.atom_coords().min(axis=0) - margin
    maxs = mol.atom_coords().max(axis=0) + margin
    xs = np.arange(mins[0], maxs[0] + spacing, spacing)
    ys = np.arange(mins[1], maxs[1] + spacing, spacing)
    zs = np.arange(mins[2], maxs[2] + spacing, spacing)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    # Flatten in Fortran order so x varies fastest, matching VTK expectations
    grid_points = np.stack([X, Y, Z], axis=-1).reshape(-1, 3, order="F")
    return (xs, ys, zs, X, Y, Z), grid_points


def compute_density(dm: np.ndarray, ao: np.ndarray, shape: Tuple[int, int, int]):
    dens_flat = np.einsum("pi,ij,pj->p", ao, dm, ao, optimize=True)
    # Use matching Fortran order to keep x fastest when reshaping
    density = dens_flat.reshape(shape, order="F")
    return density


def rotate_camera(plotter: pv.Plotter, angle_deg: float = 45.0):
    pos, focal, viewup = plotter.camera_position
    pos_v = np.array(pos)
    focal_v = np.array(focal)
    view_v = np.array(viewup)
    view_v = view_v / np.linalg.norm(view_v)
    vec = pos_v - focal_v
    angle = np.deg2rad(angle_deg)
    vec_rot = (
        vec * np.cos(angle)
        + np.cross(view_v, vec) * np.sin(angle)
        + view_v * np.dot(view_v, vec) * (1 - np.cos(angle))
    )
    new_pos = focal_v + vec_rot
    plotter.camera_position = (tuple(new_pos), tuple(focal_v), tuple(view_v))


def add_volume(
    plotter: pv.Plotter, grid, data, title: str, vmax: float, iso_only: bool
):
    # Mirror the single-panel settings: clip long tails and add an isosurface
    vmax_local = float(np.percentile(data, 99.5))
    clipped = np.clip(data, 0.0, vmax_local)

    opacity = [0.0, 0.01, 0.03, 0.06, 0.1, 0.16, 0.24, 0.34, 0.46, 0.6]
    grid["density"] = clipped.ravel(order="F")
    if not iso_only:
        plotter.add_volume(
            grid,
            scalars="density",
            cmap="viridis",
            opacity=opacity,
            clim=(0.0, vmax_local),
            shade=False,
            show_scalar_bar=False,
        )
    iso_level = 0.2 * vmax_local
    contour = grid.contour([iso_level])
    plotter.add_mesh(
        contour,
        color="orange",
        opacity=0.2,
        specular=0.3,
        specular_power=10,
    )
    plotter.add_text(title, font_size=54, color="black")


def add_diff(plotter: pv.Plotter, grid, data, vmax: float, title: str, iso_only: bool):
    grid["delta"] = np.abs(data.ravel(order="F"))
    # vmax = 0.01
    opacity = [0.0, 0.01, 0.03, 0.06, 0.1, 0.16, 0.24, 0.34, 0.46, 0.6]
    if not iso_only:
        plotter.add_volume(
            grid,
            scalars="delta",
            cmap="coolwarm",
            opacity=opacity,
            clim=(0.0, vmax),
            shade=False,
            show_scalar_bar=False,
        )
    iso_level = vmax
    contour = grid.contour([iso_level])
    plotter.add_mesh(
        contour,
        color="orange",
        opacity=0.3,
        specular=0.2,
        specular_power=5,
    )
    plotter.add_text(title, font_size=18, color="black")


def add_atoms(plotter: pv.Plotter, symbols, coords_bohr: np.ndarray):
    cloud = pv.PolyData(coords_bohr)
    colors = []
    for sym in symbols:
        colors.append(ELEMENT_COLORS.get(sym, (0.5, 0.5, 0.5)))
    cloud["color"] = np.asarray(colors)
    plotter.add_mesh(
        cloud,
        scalars="color",
        rgb=True,
        render_points_as_spheres=True,
        point_size=28,
        show_scalar_bar=False,
    )


def add_bonds(plotter: pv.Plotter, symbols, coords_bohr: np.ndarray):
    coords = coords_bohr
    n = len(coords)
    radii_bohr = {
        i: COVALENT_RADII.get(sym, 0.75) * ANG_TO_BOHR for i, sym in enumerate(symbols)
    }
    for i in range(n):
        for j in range(i + 1, n):
            r_sum = radii_bohr[i] + radii_bohr[j]
            if np.linalg.norm(coords[i] - coords[j]) <= 1.25 * r_sum:
                line = pv.Line(coords[i], coords[j])
                plotter.add_mesh(line, color="dimgray", line_width=3)


def main():
    parser = argparse.ArgumentParser(description="Plot densities and diffs grid.")
    parser.add_argument(
        "--diff-only",
        action="store_true",
        help="Only plot the two difference panels (no top-row densities).",
    )
    parser.add_argument(
        "--iso-only",
        action="store_true",
        help="Render only isosurfaces (skip volume rendering).",
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    mol_dir = base / "data_15"
    xyz_path = mol_dir / "xyz_coords.npy"
    dm_paths = {
        "CC": mol_dir / "cc_density.npy",
        "MoLe": mol_dir / "ml_density.npy",
        "MP2": mol_dir / "mp2_density.npy",
    }
    output = (
        base / "data_15_density_diff.png"
        if args.diff_only
        else base / "data_15_density_grid.png"
    )

    symbols, coords_ang = load_xyz(xyz_path)
    coords_bohr = coords_ang * ANG_TO_BOHR
    mol = build_molecule(symbols, coords_bohr)

    grid_data, grid_points = build_grid(mol, spacing=0.2, margin=2.0)
    xs, ys, zs, X, Y, Z = grid_data
    shape = (len(xs), len(ys), len(zs))

    ao = mol.eval_gto("GTOval_sph", grid_points)
    densities = {}
    for key, path in dm_paths.items():
        dm = np.load(path)
        densities[key] = compute_density(dm, ao, shape)

    diffs = {
        "MP2-CC": densities["MP2"] - densities["CC"],
        "MoLe-CC": densities["MoLe"] - densities["CC"],
        "CC-CC": densities["CC"] - densities["CC"],
    }
    zero_diff = np.zeros_like(densities["CC"])

    # NMAE: mean absolute error divided by total electron count
    n_electrons = sum(mol.nelec)
    nmae_mp2 = float(np.mean(np.abs(diffs["MP2-CC"])) / n_electrons)
    nmae_mole = float(np.mean(np.abs(diffs["MoLe-CC"])) / n_electrons)
    print(f"NMAE MP2: {nmae_mp2:.6e}")
    print(f"NMAE MoLe: {nmae_mole:.6e}")

    vmax = max(np.percentile(d, 99.5) for d in densities.values())
    vmax_diff = max(np.percentile(np.abs(d), 95.0) for d in diffs.values())

    if args.diff_only:
        plotter = pv.Plotter(
            shape=(1, 2),
            border=False,
            off_screen=True,
            window_size=(1800, 900),
        )
        plotter.set_background("white")

        plotter.subplot(0, 0)
        add_diff(
            plotter,
            pv.StructuredGrid(X, Y, Z),
            diffs["MP2-CC"],
            vmax_diff,
            "",  # "Error(MP2)",
            args.iso_only,
        )
        add_atoms(plotter, symbols, coords_bohr)
        add_bonds(plotter, symbols, coords_bohr)

        plotter.subplot(0, 1)
        add_diff(
            plotter,
            pv.StructuredGrid(X, Y, Z),
            diffs["MoLe-CC"],
            vmax_diff,
            "",  # "Error(MoLe)",
            args.iso_only,
        )
        add_atoms(plotter, symbols, coords_bohr)
        add_bonds(plotter, symbols, coords_bohr)

        plotter.link_views()
        plotter.view_isometric()
        plotter.camera.zoom(1.2)

    else:
        plotter = pv.Plotter(
            shape=(2, 3),
            border=False,
            off_screen=True,
            window_size=(1800, 900),
        )
        plotter.set_background("white")

        # Row 1: MP2, ML, CC
        plotter.subplot(0, 0)
        add_volume(
            plotter,
            pv.StructuredGrid(X, Y, Z),
            densities["MP2"],
            "MP2",
            vmax,
            args.iso_only,
        )
        add_atoms(plotter, symbols, coords_bohr)
        add_bonds(plotter, symbols, coords_bohr)

        plotter.subplot(0, 1)
        add_volume(
            plotter,
            pv.StructuredGrid(X, Y, Z),
            densities["MoLe"],
            "MoLe",
            vmax,
            args.iso_only,
        )
        add_atoms(plotter, symbols, coords_bohr)
        add_bonds(plotter, symbols, coords_bohr)

        plotter.subplot(0, 2)
        add_volume(
            plotter,
            pv.StructuredGrid(X, Y, Z),
            densities["CC"],
            "CC",
            vmax,
            args.iso_only,
        )
        add_atoms(plotter, symbols, coords_bohr)
        add_bonds(plotter, symbols, coords_bohr)

        # Row 2: differences
        plotter.subplot(1, 0)
        add_diff(
            plotter,
            pv.StructuredGrid(X, Y, Z),
            diffs["MP2-CC"],
            vmax_diff,
            "",  # "Error(MP2)",
            args.iso_only,
        )
        add_atoms(plotter, symbols, coords_bohr)
        add_bonds(plotter, symbols, coords_bohr)

        plotter.subplot(1, 1)
        add_diff(
            plotter,
            pv.StructuredGrid(X, Y, Z),
            diffs["MoLe-CC"],
            vmax_diff,
            "",  # "Error(MoLe)",
            args.iso_only,
        )
        add_atoms(plotter, symbols, coords_bohr)
        add_bonds(plotter, symbols, coords_bohr)

        plotter.subplot(1, 2)
        add_diff(plotter, pv.StructuredGrid(X, Y, Z), zero_diff, vmax_diff, "")

        plotter.link_views()
        plotter.view_isometric()
        plotter.camera.zoom(1.2)

    plotter.show(screenshot=str(output), auto_close=True)
    print(f"Saved grid plot to {output}")


if __name__ == "__main__":
    main()
