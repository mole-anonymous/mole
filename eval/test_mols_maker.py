import argparse
import os

from omegaconf import OmegaConf
from pubchempy import get_compounds
from tqdm import tqdm

# In case training dataset includes less elements
# allowable_elements = {'H', 'C', 'N', 'O', 'S'} # should be supported by egsmole
allowable_elements = {'H', 'C', 'N', 'O'} 
current_file_path = os.path.abspath(__file__)
package_dir = os.path.dirname(os.path.dirname(current_file_path))

def parser_helper():
    # set up parser:
    parser = argparse.ArgumentParser(description="Test dataset preparation")
    parser.add_argument(
        "--config_profile_path",
        type=str,
        default=os.path.join(package_dir, "configs/profile/my_profile.yaml"),
        help="Path to the config file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="geometries",
        help="Output directory for XYZ trajectories. Writes <output_dir>/<test_set_name>.xyz. Use '-' to disable writing.",
    )
    args = parser.parse_args()
    return args


def process_mol_list(
    mol_list: list,
    output_path: str,
    allowable_elements: set,
    identifier_type: str,
):
    xyz_traj = ""
    for mol in tqdm(mol_list, desc="Processing molecules", unit=" mol"):
        compounds = get_compounds(mol, identifier_type, record_type="3d")
        if not compounds:
            tqdm.write(f"[Warning] No 3D structure found for {mol}")
            continue

        xyz = [(atom.element, [atom.x, atom.y, atom.z]) for atom in compounds[0].atoms]
        elements = set(atom.element for atom in compounds[0].atoms)
        if not elements.issubset(allowable_elements):
            tqdm.write(
                f"[Warning] Skipping {mol} due to unsupported elements: {elements - allowable_elements}"
            )
            continue

        xyz_str = f"{len(xyz)}\n"
        xyz_str += f"Generated from pubchem. Molecule: {mol}\n"  # comment line with molecule identifier
        xyz_str += "\n".join(
            f"{elem} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}" for elem, coord in xyz
        )

        xyz_traj += xyz_str + "\n"
    
    with open(output_path, "w") as f:
        f.write(xyz_traj)
    print(f"Wrote XYZ trajectory with {len(mol_list)} molecules to {output_path}")


def main():
    args = parser_helper()

    # get dataset path prefix from config
    profile_cfg = OmegaConf.load(args.config_profile_path)
    if hasattr(profile_cfg, "dataset_path_prefix"):
        dataset_path_prefix = profile_cfg.dataset_path_prefix
        os.makedirs(dataset_path_prefix, exist_ok=True)
    else:
        dataset_path_prefix = "."

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    path_for_alcohols = os.path.join(output_dir, "alcohols" + ".xyz")
    # ['CO', 'CCO', 'CCCO', 'CCCCO', 'CCCCCO', 
    #  'CCCCCCO', 'CCCCCCCO', 'CCCCCCCCO', 'CCCCCCCCCO']
    my_mol_smiles_alcohols = ['C' * i + 'O' for i in range(7, 14)]
    process_mol_list(
        my_mol_smiles_alcohols,
        path_for_alcohols,
        allowable_elements,
        identifier_type="smiles",
    )

    path_for_alkanes = os.path.join(output_dir, "alkanes" + ".xyz")
    my_mol_smiles_alkanes = ['C' * i for i in range(8, 15)]
    # ['C', 'CC', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC',
    #  'CCCCCCC', 'CCCCCCCC', 'CCCCCCCCC', 'CCCCCCCCCC']
    process_mol_list(
        my_mol_smiles_alkanes,
        path_for_alkanes,
        allowable_elements,
        identifier_type="smiles",
    )

    path_for_extended_alkanes = os.path.join(output_dir, "extended_alkanes" + ".xyz")
    my_mol_smiles_extended_alkanes = ['C' * i for i in range(13, 19)]
    process_mol_list(
        my_mol_smiles_extended_alkanes,
        path_for_extended_alkanes,
        allowable_elements,
        identifier_type="smiles",
    )

    path_for_amino_acids = os.path.join(output_dir, "amino_acids" + ".xyz")
    my_mol_names_amino_acids = [
        "Alanine",
        "Arginine",
        "Asparagine",
        "Aspartate",
        "Cysteine",
        "Glutamine",
        "Glutamate",
        "Glycine",
        "Histidine",
        "Isoleucine",
        "Leucine",
        "Lysine",
        "Methionine",
        "Phenylalanine",
        "Proline",
        "Serine",
        "Threonine",
        "Tryptophan",
        "Tyrosine",
        "Valine",
    ]
    process_mol_list(
        my_mol_names_amino_acids,
        path_for_amino_acids,
        allowable_elements,
        identifier_type="name",
    )

if __name__ == "__main__":
    main()
