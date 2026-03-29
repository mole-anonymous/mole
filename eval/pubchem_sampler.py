import gzip
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

periodic_table = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    # "S": 16,
}
inverse_periodic_table = {v: k for k, v in periodic_table.items()}

allowed_atomic_numbers = set(periodic_table.values())

## to get this file, go to https://pubchem.ncbi.nlm.nih.gov/classification/
# either search for "drugbank" or go to PubChem Compound TOC > Information Sources > DrugBank
# then click on "Download", select: Coordinate Type = 3D, and click "JSON" format to start download.
# file name will include the query name (which is temporary for 8 hours, so rename it to something permanent).
file_name = "PubChem_compound_DrugBank.json"
sample_size = 100
max_heavy_atoms = 20  # Maximum number of heavy atoms to consider for sampling
num_heavy_atoms = 14  # Target number of heavy atoms for final selection

def plot_histogram_heavy(
    df: pd.DataFrame,
    indices: Sequence[int],
    bins: int = 50,
    xlabel: str = "Number of Heavy Atoms",
    ylabel: str = "Frequency",
    title: str = "Distribution of Heavy Atom Counts (Allowed Indices)",
) -> None:
    count_heavy_list = df.loc[indices, "count.heavy_atom"].tolist()
    plt.hist(count_heavy_list, bins=bins, edgecolor="black")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(f"{title.replace(' ', '_')}.png")
    # plt.show()
    plt.cla()


def has_allowed_atoms(elements: Sequence[int]) -> bool:
    """elements is a list of atomic numbers. Ensure all are in the allowed set."""
    atomic_numbers = set(elements)
    return atomic_numbers.issubset(allowed_atomic_numbers)


def has_even_num_electrons(elements: Sequence[int]) -> bool:
    # elements is a list of atomic numbers
    total_electrons = sum(elements)
    return total_electrons % 2 == 0


def _has_coords(entry: Any) -> bool:
    """Return True if coords.conformers looks like a list with at least one conformer containing x,y,z arrays."""
    if isinstance(entry, list) and len(entry) > 0 and isinstance(entry[0], dict):
        keys = entry[0].keys()
        return all(k in keys for k in ("x", "y", "z"))
    return False


def get_xyz_list(df: pd.DataFrame, index: int) -> List[Tuple[str, List[float]]]:
    elements = df["atoms.element"].iloc[index]
    coords_raw = [df["coords.conformers"].iloc[index][0][r] for r in "xyz"]
    coords = list(map(list, zip(*coords_raw)))
    # Map atomic numbers to symbols for XYZ format
    symbols = [inverse_periodic_table.get(int(z), str(z)) for z in elements]
    xyz = list(zip(symbols, coords))
    return xyz


# --- Portable save/load helpers for list[tuple[str, list[float]]] ---


def _to_serializable_atoms(xyz_list: List[Tuple[str, List[float]]]) -> List[List[Any]]:
    """Ensure JSON-serializable: [[symbol, [x,y,z]], ...] with float coords."""
    ser = []
    for sym, coord in xyz_list:
        x, y, z = float(coord[0]), float(coord[1]), float(coord[2])
        ser.append([str(sym), [x, y, z]])
    return ser


def save_xyz_as_jsonl_gz(
    df: pd.DataFrame, indices: Sequence[int], out_path: str
) -> None:
    """Save molecules as JSONL.GZ, each line: {
        "cid": <optional>, "heavy": int, "atoms": [[sym,[x,y,z]], ...]
    }"""
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for idx in indices:
            # metadata
            cid: Optional[Any] = None
            if "id.id.cid" in df.columns:
                cid = df["id.id.cid"].iloc[idx]
            elif "id.cid" in df.columns:
                cid = df["id.cid"].iloc[idx]
            heavy = int(df.at[idx, "count.heavy_atom"])
            atoms = _to_serializable_atoms(get_xyz_list(df, idx))
            rec: Dict[str, Any] = {"atoms": atoms, "heavy": heavy}
            if cid is not None:
                rec["cid"] = (
                    int(cid)
                    if isinstance(cid, (int, np.integer))
                    or (isinstance(cid, str) and cid.isdigit())
                    else cid
                )
            f.write(json.dumps(rec) + "\n")


def load_xyz_from_jsonl_gz(path: str) -> List[List[Tuple[str, List[float]]]]:
    """Load back as list[list[tuple[str, list[float]]]]."""
    molecules: List[List[Tuple[str, List[float]]]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            atoms = obj.get("atoms", [])
            mol: List[Tuple[str, List[float]]] = [
                (sym, [float(c[0]), float(c[1]), float(c[2])]) for sym, c in atoms
            ]
            molecules.append(mol)
    return molecules


def get_xyz_string(df: pd.DataFrame, index: int) -> str:
    xyz = get_xyz_list(df, index)
    xyz_str = "\n".join(
        [
            f"{atom[0]} {' '.join(map(lambda v: f'{float(v):.6f}', atom[1]))}"
            for atom in xyz
        ]
    )
    return xyz_str


def main():
    with open(file_name, "r") as f:
        data = json.load(f)
    data = data["PC_Compounds"]  # remove top-level key
    df = pd.json_normalize(data)
    # breakup nested structures
    df = pd.json_normalize(df.to_dict(orient="records"))
    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, list) and len(x) == 1).all():
            df[col] = df[col].apply(lambda x: x[0])
            for key in (
                df[col]
                .apply(lambda x: x.keys() if isinstance(x, dict) else [])
                .explode()
                .unique()
            ):
                df[f"{col}.{key}"] = df[col].apply(
                    lambda x: x.get(key) if isinstance(x, dict) else None
                )
            df.drop(columns=[col], inplace=True)

    # Combine filters: allowed elements, even electrons, has coordinates
    mask_allowed = df["atoms.element"].apply(has_allowed_atoms)
    print(
        f"Number of allowed indices after allowed atoms check: {int(mask_allowed.sum())}"
    )

    mask_even = df.loc[mask_allowed, "atoms.element"].apply(has_even_num_electrons)
    # Build overall mask step-by-step for transparency
    mask_even_full = pd.Series(False, index=df.index)
    mask_even_full.loc[mask_allowed.index[mask_allowed]] = mask_even.values
    print(
        f"Number of allowed indices after even electron check: {int(mask_even_full.sum())}"
    )

    # Coordinates presence check only on those passing previous filters
    mask_coords_partial = df.loc[mask_even_full, "coords.conformers"].apply(_has_coords)
    mask_coords_full = pd.Series(False, index=df.index)
    mask_coords_full.loc[mask_even_full.index[mask_even_full]] = (
        mask_coords_partial.values
    )

    filtered_indices = df.index[
        (mask_allowed) & (mask_even_full) & (mask_coords_full)
    ].tolist()
    print(f"Number of indices after coordinates check: {len(filtered_indices)}")

    if len(filtered_indices) == 0:
        print("No molecules matched all criteria.")
        return

    # Plot main distribution on filtered set
    plot_histogram_heavy(
        df, filtered_indices, title="Distribution of Heavy Atom Counts (Filtered)"
    )

    # Weighted sampling by heavy atom count (fallback to uniform if all zero)
    # # Filter out molecules with more than 20 heavy atoms
    # filtered_indices = [
    #     i for i in filtered_indices if df.at[i, "count.heavy_atom"] <= max_heavy_atoms
    # ]
    # Instead, only keep those of size 14
    filtered_indices = [
        i for i in filtered_indices if df.at[i, "count.heavy_atom"] == num_heavy_atoms
    ]
    heavy_counts = df.loc[filtered_indices, "count.heavy_atom"].to_numpy(dtype=float)
    total = heavy_counts.sum()
    if total > 0:
        weights = heavy_counts / total
    else:
        weights = np.ones_like(heavy_counts) / len(heavy_counts)

    size = min(sample_size, len(filtered_indices))
    np.random.seed(42)  # for reproducibility
    sampled_indices = np.random.choice(
        filtered_indices, size=size, replace=False, p=weights
    )

    # Sort sampled molecules by heavy atom count (ascending)
    sampled_indices_sorted = sorted(
        sampled_indices, key=lambda i: df.at[i, "count.heavy_atom"]
    )

    # Plot sampled distribution
    plot_histogram_heavy(
        df, sampled_indices_sorted, title="Distribution of Heavy Atom Counts (Sampled)"
    )

    # Save XYZ: proper multi-molecule format (per-molecule atom count + comment line)
    out_file = "geometries/pubchem.xyz"
    with open(out_file, "w") as f:
        for idx in sampled_indices_sorted:
            elements = df["atoms.element"].iloc[idx]
            n_atoms = len(elements)
            heavy = int(df.at[idx, "count.heavy_atom"])
            # Optional identifier for comment line
            cid = None
            if "id.id.cid" in df.columns:
                cid = df["id.id.cid"].iloc[idx]
            elif "id.cid" in df.columns:
                cid = df["id.cid"].iloc[idx]
            comment = (
                f"CID={cid} heavy={heavy}"
                if cid is not None
                else f"index={idx} heavy={heavy}"
            )

            xyz_block = get_xyz_string(df, idx)
            f.write(f"{n_atoms}\n{comment}\n{xyz_block}\n")

    print(f"Sampled molecules saved to {out_file}")

    # xyz_lists = []
    # for idx in sampled_indices_sorted:
    #     xyz_list = get_xyz_list(df, idx)
    #     xyz_lists.append(xyz_list)

    # out_file_jsonl = "geometries/pubchem.jsonl.gz"
    # save_xyz_as_jsonl_gz(df, sampled_indices_sorted, out_file_jsonl)
    # print(f"Sampled molecules saved to {out_file_jsonl}")


if __name__ == "__main__":
    main()
