import numpy as np
from scipy.io import loadmat
import urllib.request
from omegaconf import OmegaConf
import os
import argparse
from tqdm import tqdm

from egsmole.utils.hf_utils import Z_TO_SYMBOL

MAX_MEM = 64000  # in MB
BASIS = "def2-svp"
QM7_URL = "http://www.quantum-machine.org/data/qm7.mat"

current_file_path = os.path.abspath(__file__)
package_dir = os.path.dirname(os.path.dirname(current_file_path))


def parser_helper():
    # set up parser:
    parser = argparse.ArgumentParser(description="QM7 dataset preparation")
    parser.add_argument(
        "--config_profile_path",
        type=str,
        default=os.path.join(package_dir, "configs/profile/my_profile.yaml"),
        help="Path to the config file",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=None,
        help="Length of dataset to use (only if custom is None)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--random", action="store_true", default=False, help="Use random subset of qm7"
    )
    group.add_argument(
        "--indices_file",
        type=str,
        default=None,
        help="Path to a text file with indices to use (one per line or whitespace separated). Mutually exclusive with --random.",
    )
    parser.add_argument(
        "--indices_out",
        type=str,
        default=None,
        help="Optional path to write indices used (defaults to <data_path>/selected_indices.txt)",
    )
    args = parser.parse_args()
    return args


def save_mols(
    mol_list: list[list[tuple[int, list[tuple[str, list[float]]]]]],
    output_path: str,
):
    with open(output_path, "w") as f:
        for idx, mol in tqdm(mol_list, desc="Processing molecules", unit=" mol"):
            xyz_str = f"{len(mol)}\n"
            xyz_str += f"Generated from QM7. Molecule index: {idx}\n"  # comment line with molecule identifier
            xyz_str += "\n".join(
                f"{elem} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}" for elem, coord in mol
            )

            xyz_str = xyz_str + "\n"
            f.write(xyz_str)

    print(f"Wrote XYZ file with {len(mol_list)} molecules to {output_path}")


def main():
    args = parser_helper()

    # get dataset path prefix from config
    profile_cfg = OmegaConf.load(args.config_profile_path)
    dataset_path_prefix = profile_cfg.dataset_path_prefix

    # download QM7 dataset if not already present
    path_of_mat = os.path.join(dataset_path_prefix, "qm7.mat")
    if not os.path.exists(path_of_mat):
        print(f"Downloading QM7 dataset from {QM7_URL}...")
        urllib.request.urlretrieve(QM7_URL, path_of_mat)
        print("Download complete.")
    else:
        print("QM7 dataset already exists.")

    # load data
    mat_data = loadmat(path_of_mat)
    dataset_length = mat_data["Z"].shape[0]  # total number of molecules
    print(dataset_length, "molecules in QM7 dataset.")

    np.random.seed(42)  # For reproducibility of random selections

    # determine dataset length and custom options
    dataset_path_suffix = "qm7"
    used_indices = None
    total_molecules = mat_data["Z"].shape[0]
    if args.indices_file is not None:
        # load indices from file
        with open(args.indices_file, "r") as f:
            contents = f.read()
        try:
            tokens = contents.split()
            used_indices = [int(tok) for tok in tokens]
        except ValueError:
            raise ValueError("indices_file contains non-integer entries.")
        if len(used_indices) == 0:
            raise ValueError("indices_file is empty or contains no valid indices.")
        # validate range
        invalid = [i for i in used_indices if i < 0 or i >= total_molecules]
        if invalid:
            raise ValueError(
                f"indices_file contains out-of-range indices: {invalid[:5]}{'...' if len(invalid) > 5 else ''}"
            )
        dataset_length = len(used_indices)
        dataset_path_suffix += f"_{dataset_length}_indices"
    elif args.length is not None:
        dataset_length = args.length
        dataset_path_suffix += "_" + str(dataset_length)
        if args.random:
            random_indices = np.random.choice(
                total_molecules, size=dataset_length, replace=False
            )
            used_indices = random_indices.tolist()
            dataset_path_suffix += "_random"
        else:
            used_indices = list(range(dataset_length))
    else:
        # full dataset
        used_indices = list(range(dataset_length))

    data_path = os.path.join(dataset_path_prefix, dataset_path_suffix)
    os.makedirs(data_path, exist_ok=True)
    print(f"Using data path: {data_path}")

    # write out the indices used
    indices_out_path = (
        args.indices_out
        if args.indices_out is not None
        else os.path.join(data_path, "selected_indices.txt")
    )
    indices_out_dir = os.path.dirname(indices_out_path)
    if indices_out_dir and not os.path.exists(indices_out_dir):
        os.makedirs(indices_out_dir, exist_ok=True)
    with open(indices_out_path, "w") as f:
        for idx in used_indices:
            f.write(f"{idx}\n")
    print(f"Wrote selected indices to {indices_out_path}")

    # write out the indices used
    indices_out_path = (
        args.indices_out
        if args.indices_out is not None
        else os.path.join(data_path, "selected_indices.txt")
    )
    indices_out_dir = os.path.dirname(indices_out_path)
    if indices_out_dir and not os.path.exists(indices_out_dir):
        os.makedirs(indices_out_dir, exist_ok=True)
    with open(indices_out_path, "w") as f:
        for idx in used_indices:
            f.write(f"{idx}\n")
    print(f"Wrote selected indices to {indices_out_path}")

    mol_list = []
    for idx in used_indices:
        # Original per-molecule logic exactly as before
        z = mat_data["Z"][idx][mat_data["Z"][idx] != 0]
        r = mat_data["R"][idx][mat_data["Z"][idx] != 0]
        z = np.array(z, dtype=int)
        r *= 0.529177  # convert to angstrom!
        xyz = list(zip(z, r))
        xyz = [(Z_TO_SYMBOL[a[0]], [float(b) for b in a[1]]) for a in xyz]

        mol_list.append((idx, xyz))

    xyz_output_path = os.path.join(data_path, f"{dataset_path_suffix}.xyz")
    save_mols(mol_list, xyz_output_path)
    # print(f"xyz file saved to {xyz_output_path}")

    print(f"Done preparing QM7 dataset (or subset).")
    print(f"Dataset saved to {data_path}")
    print("Make sure to config now has:-")
    print(f" dataset_path: {dataset_path_prefix}/{dataset_path_suffix}/")
    print(f" dataset.dataprep.xyz_path: {xyz_output_path}")

if __name__ == "__main__":
    main()
