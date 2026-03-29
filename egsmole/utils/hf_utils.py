# import basis_set_exchange as bse
import warnings

# from math import factorial
import e3nn
import e3nn.o3 # seems important for e3nn to work properly
import numpy as np
import torch
from pyscf import gto, scf

warnings.filterwarnings("ignore")
from egsmole.utils.localize_utils import localize

element_to_index = {
    "H": 0,
    "He": 1,
    "Li": 2,
    "Be": 3,
    "B": 4,
    "C": 5,
    "N": 6,
    "O": 7,
    "F": 8,
    "Ne": 9,
    "Na": 10,
    "Mg": 11,
    "Al": 12,
    "Si": 13,
    "P": 14,
    "S": 15,
    "Cl": 16,
    "Ar": 17,
}
int_to_p = {1: "e", -1: "o"}


# Keep a single canonical element list
# fmt: off
ELEMENTS = [
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr",
]
# fmt: on

# Often more useful:
SYMBOL_TO_Z = {sym: z for z, sym in enumerate(ELEMENTS, start=1)}
Z_TO_SYMBOL = {z: sym for z, sym in enumerate(ELEMENTS, start=1)}


def calculate_hf_mos(
    mol_string,
    basis_set="def2-svp",
    integral_accuracy=1e-12,
    scf_conv_tol=1e-10,
    scf_conv_tol_grad=1e-7,
    init_guess_mo_coeff=None,
    mo_energy=False,
):
    # Define the molecule
    mol = gto.Mole()
    mol.atom = mol_string
    mol.basis = basis_set
    mol.build()

    # Create the HF (Hartree-Fock) object
    restricted = True
    if restricted:
        mf = scf.RHF(mol)
    else:
        mf = scf.UHF(mol)

    # Set SCF convergence tolerance
    mf.conv_tol = scf_conv_tol
    mf.conv_tol_grad = scf_conv_tol_grad

    # Set the initial guess if provided
    if init_guess_mo_coeff is not None:
        mf.init_guess = "chkfile"
        mf.mo_coeff = init_guess_mo_coeff
    else:
        mf.init_guess = "minao"

    # Run the HF calculation
    mf.kernel()

    # # Extract MO energies
    mo_energies = mf.mo_energy
    total_energy = mf.e_tot
    fock = mf.get_fock()

    mo_coeff_localized = localize(mol, mf.mo_coeff, fock)

    mo_coeff = torch.tensor(mf.mo_coeff).to(
        dtype=torch.float32
    )  # Molecular orbital coefficients
    mo_coeff_localized = torch.tensor(mo_coeff_localized).to(
        dtype=torch.float32
    )  # Localized molecular orbital coefficients

    mo_energies = torch.tensor(mo_energies).to(
        dtype=torch.float32
    )  # Molecular orbital energies
    total_energy = torch.tensor(total_energy).to(dtype=torch.float32)

    if mo_energy:
        return mol, mo_coeff, mo_coeff_localized, mo_energies, total_energy
    else:
        return mol, mo_coeff, mo_coeff_localized
    # return mol, mo_coeff, mo_coeff_localized


def convert_string_to_numpy(mol_string):
    # Split the string into lines and remove leading/trailing whitespaces
    lines = mol_string.strip().split("\n")

    # Extract the coordinates and convert them to floats
    coordinates = []
    for line in lines:
        elements = line.split()
        coordinates.append([float(element) for element in elements[1:]])

    # Convert the coordinates to a numpy array
    coordinates = np.array(coordinates)
    return coordinates


def convert_numpy_to_string(atoms, rotated_coordinates):
    return "\n".join(
        f"{atom} {coord[0]} {coord[1]} {coord[2]}"
        for atom, coord in zip(atoms, rotated_coordinates)
    )


def get_max_n_per_l_for_basis(basis_set_name="sto-3g", up_to_element="O"):
    # List of elements to consider (you can extend this as needed)

    elements = ELEMENTS[: ELEMENTS.index(up_to_element) + 1]

    # Iterate over each element and load its basis set information
    max_n_per_l = {}
    for element in elements:
        try:
            basis = gto.load(basis_set_name, element)

            n_per_l = {}
            for shell in basis:
                l = shell[
                    0
                ]  # angular momentum quantum number (0 for s, 1 for p, 2 for d, ...)
                n_per_l[l] = n_per_l.get(l, 0) + 1

            for l, n in n_per_l.items():
                max_n_per_l[l] = max(max_n_per_l.get(l, 0), n)

        except RuntimeError:
            pass

    return max_n_per_l


def atomtypes_to_mols(atom_types, basis_set):
    # Create a string suitable for PySCF, using (0, 0, 0) for positions
    mol_str = "\n".join([f"{atom_type} 0.0 0.0 0.0" for atom_type in atom_types])
    # Build the molecule with PySCF
    mol = gto.M(atom=mol_str, basis=basis_set)
    return mol


def mos_to_irrep_strings(mol):
    ao_labels = mol.ao_labels(fmt="%d,%2s,%s%-0s")

    irrep_string_per_atom = {}
    atom_type_embedding_per_atom = {}
    irreps_string = ""
    current_atom = -1
    for ao in ao_labels:
        atom_idx = int(ao.split(",")[0])
        atom_type_string = ao.split(",")[1]
        orbital = ao.split(",")[2]

        if current_atom != atom_idx:
            atom_type_embedding_per_atom[atom_idx] = element_to_index[
                atom_type_string.strip()
            ]
            if current_atom != -1:
                irreps_string = irreps_string[:-1]
                irrep_string_per_atom[current_atom] = irreps_string

            irreps_string = ""
            current_atom = atom_idx

        if orbital[1] == "s":
            irreps_string += "1x0e+"
        elif orbital[1] == "p" and orbital[2] == "x":
            irreps_string += "1x1o+"
        elif orbital[1] == "d" and orbital[2] == "x" and orbital[3] == "y":
            irreps_string += "1x2e+"
    irreps_string = irreps_string[:-1]
    irrep_string_per_atom[current_atom] = irreps_string
    atom_type_embedding_per_atom[current_atom] = element_to_index[
        atom_type_string.strip()
    ]

    return atom_type_embedding_per_atom, irrep_string_per_atom


def embed_mos_on_atoms(
    mo_coeff_in,
    max_n_per_l,
    irrep_string_per_atom,
    atom_type_embedding_per_atom,
    mo_energies=None,
    dtype=torch.float32,
):
    mo_coeff = mo_coeff_in.to(dtype=dtype, device='cpu')
    # hack to fix d orbitals
    fix_D = fix_d_orbitals(
        atom_type_embedding_per_atom, irrep_string_per_atom, nbas=mo_coeff.shape[0]
    ).to(dtype=dtype)
    mo_coeff = fix_D.T @ mo_coeff

    mo_coeff = mo_coeff.T

    # The target multiplicities for each l-value; needs to be >= the max multiplicity for the basis set
    max_atoms = len(element_to_index)
    target_ls = np.array([n for l, n in max_n_per_l.items()])  # np.array([6, 3, 1, 0])
    slice_start = 0
    mo_embeddings_padded = []
    mo_embeddings_padded_per_atom_with_atom_idx = []
    int_to_p = {1: "e", -1: "o"}
    for atom_idx, atom_irrep in irrep_string_per_atom.items():
        mo_irreps = e3nn.o3.Irreps(atom_irrep)
        l_counts = np.array(
            [mo_irreps.ls.count(l) for l in range(len(target_ls))]
        )  # counts how many of each l-value there are
        l_diff = target_ls - l_counts
        diff_irreps = e3nn.o3.Irreps(
            ("".join([f"{m}x{l}{int_to_p[(-1) ** l]}+" for l, m in enumerate(l_diff)]))[
                :-1
            ]
        ).simplify()

        mo_irreps_padded = mo_irreps + diff_irreps
        mo_irreps_padded_sorted, permute_idx, inverse_permute_idx = (
            mo_irreps_padded.sort()
        )
        slice_list = mo_irreps_padded.slices()
        [slice_list[i] for i in permute_idx]
        slice_list_inverse_permute = [slice_list[i] for i in inverse_permute_idx]

        atom_coefs = mo_coeff[:, slice_start : slice_start + mo_irreps.dim]
        atom_coeffs_paddded = torch.nn.functional.pad(
            torch.tensor(atom_coefs), (0, diff_irreps.dim), value=0
        )
        atom_coeffs_paddded = torch.cat(
            [atom_coeffs_paddded[:, slice] for slice in slice_list_inverse_permute],
            axis=-1,
        )

        if mo_energies:
            # TODO: Check if this is correct and also we might need to embed this better; rescale maybe?
            # mo energies can be obtained from mf.mo_energy
            mo_energy = torch.repeat_interleave(
                mo_energies[None], atom_coefs.shape[0], dim=0
            )
            atom_coeffs_paddded = torch.cat([mo_energy, atom_coeffs_paddded], dim=-1)
            mo_irreps_padded_sorted = (
                e3nn.o3.Irreps(f"{1}x0e") + mo_irreps_padded_sorted
            )

        atom_type_one_hot = torch.repeat_interleave(
            torch.nn.functional.one_hot(
                torch.tensor(atom_type_embedding_per_atom[atom_idx]),
                num_classes=max_atoms,
            )[None],
            atom_coefs.shape[0],
            dim=0,
        )

        atom_coeffs_paddded_with_atom_idx = torch.cat(
            [atom_type_one_hot, atom_coeffs_paddded], dim=-1
        )
        mo_irreps_padded_sorted_with_atom_idx = (
            e3nn.o3.Irreps(f"{max_atoms}x0e") + mo_irreps_padded_sorted
        )

        slice_start += mo_irreps.dim
        mo_embeddings_padded.append(atom_coeffs_paddded[None])
        mo_embeddings_padded_per_atom_with_atom_idx.append(
            atom_coeffs_paddded_with_atom_idx[None]
        )

    mo_embeddings_padded = torch.cat(mo_embeddings_padded, dim=0).swapaxes(0, 1)
    mo_irreps_padded_sorted = mo_irreps_padded_sorted.simplify()

    mo_embeddings_padded_with_atom_idx = torch.cat(
        mo_embeddings_padded_per_atom_with_atom_idx, dim=0
    ).swapaxes(0, 1)
    mo_irreps_padded_sorted_with_atom_idx = (
        mo_irreps_padded_sorted_with_atom_idx.simplify()
    )

    return (
        mo_embeddings_padded,
        mo_irreps_padded_sorted,
        mo_embeddings_padded_with_atom_idx,
        mo_irreps_padded_sorted_with_atom_idx,
    )


def fix_d_orbitals(atom_type_embedding_per_atom, irrep_string_per_atom, nbas):
    permutation_mat = torch.tensor(
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=torch.float32
    )

    # atom_type_embedding_per_atom, irrep_string_per_atom = mos_to_irrep_strings(mol)
    # # print(irrep_string_per_atom)
    # nbas = mol.nao

    first_D = torch.zeros((nbas, nbas), dtype=torch.float32)
    counter = 0
    for irrep_string in irrep_string_per_atom.values():
        # default behavior
        rot_mat = (
            e3nn.o3.Irreps(irrep_string)
            .D_from_matrix(torch.eye(3))
            .to(dtype=torch.float32)
        )

        # instead, let's have special rule for 1x2e
        ncol_counter = 0
        # let's build rot_mat slowly:
        for idx, irrep in enumerate(irrep_string.split("+")):
            # print(irrep)
            if irrep == "1x2e":
                irrep_rot_mat = (
                    e3nn.o3.Irreps(irrep)
                    .D_from_matrix(permutation_mat)
                    .to(dtype=torch.float32)
                )
            else:
                irrep_rot_mat = (
                    e3nn.o3.Irreps(irrep)
                    .D_from_matrix(torch.eye(3))
                    .to(dtype=torch.float32)
                )
            ncol = irrep_rot_mat.shape[0]
            rot_mat[
                ncol_counter : ncol_counter + ncol, ncol_counter : ncol_counter + ncol
            ] = irrep_rot_mat
            ncol_counter += ncol

        n_rows = n_cols = rot_mat.shape[0]
        first_D[counter : counter + n_rows, counter : counter + n_cols] = rot_mat
        counter += n_rows

    # print(first_D.shape)
    # plt.matshow(first_D, cmap='coolwarm')
    return first_D


def get_D_for_S(
    atom_type_embedding_per_atom, irrep_string_per_atom, nbas, random_rotation
):
    D_for_S = np.zeros((nbas, nbas), dtype=np.float32)
    counter = 0
    for irrep_string in irrep_string_per_atom.values():
        rot_mat = (
            e3nn.o3.Irreps(irrep_string)
            .D_from_matrix(torch.tensor(random_rotation))
            .to(dtype=torch.float32)
        )

        ncol_counter = 0
        # let's build rot_mat slowly:
        for idx, irrep in enumerate(irrep_string.split("+")):
            irrep_rot_mat = (
                e3nn.o3.Irreps(irrep)
                .D_from_matrix(torch.tensor(random_rotation))
                .to(dtype=torch.float32)
            )
            if irrep == "1x2e":
                # temp_random_rotation = random_rotation
                permutation_mat = torch.tensor(
                    [[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=torch.float32
                )
                temp_random_rotation = random_rotation @ permutation_mat.T
                temp_random_rotation = permutation_mat @ temp_random_rotation
                irrep_rot_mat = (
                    e3nn.o3.Irreps(irrep)
                    .D_from_matrix(torch.tensor(temp_random_rotation))
                    .to(dtype=torch.float32)
                )

            ncol = irrep_rot_mat.shape[0]
            rot_mat[
                ncol_counter : ncol_counter + ncol, ncol_counter : ncol_counter + ncol
            ] = irrep_rot_mat
            ncol_counter += ncol

        # print(rot_mat.shape)
        n_rows = n_cols = rot_mat.shape[0]
        D_for_S[counter : counter + n_rows, counter : counter + n_cols] = rot_mat
        counter += n_rows

    return D_for_S


def get_core_electrons(mol):
    core_electrons = 0
    for atom in mol._atom:  # Access the internal atom list
        atomic_number = gto.charge(
            atom[0]
        )  # Get the atomic number from the atom symbol
        if atomic_number <= 2:  # H, He
            continue
        elif atomic_number <= 10:  # Li to Ne
            core_electrons += 2
        elif atomic_number <= 18:  # Na to Ar
            core_electrons += 10
        elif atomic_number <= 36:  # K to Kr
            core_electrons += 18
        elif atomic_number <= 54:  # Rb to Xe
            core_electrons += 36
        elif atomic_number <= 86:  # Cs to Rn
            core_electrons += 54
        else:  # Fr and beyond
            core_electrons += 86
    return core_electrons // 2


def get_transformation_matrices(C_from, C_to, n_occ, ovlp: torch.Tensor):
    """Returns transformation matrices between two MO bases.

    Computes (with AO overlap matrix S):
        U_occ  = C_to_occ^T  S  C_from_occ
        U_virt = C_to_virt^T S  C_from_virt

    This maps coefficients/amplitudes from the "from" basis to the "to" basis.

    This is torch-only and expects the AO overlap matrix `ovlp` to be provided by
    the caller *already on the correct device/dtype*.
    """

    if ovlp is None:
        raise ValueError("Overlap matrix `ovlp` must be provided (torch Tensor on correct device/dtype).")
    if not isinstance(ovlp, torch.Tensor):
        raise TypeError(f"Overlap matrix `ovlp` must be a torch.Tensor, got {type(ovlp)}")

    C_from_occ = C_from[:, :n_occ]
    C_from_virt = C_from[:, n_occ:]
    C_to_occ = C_to[:, :n_occ]
    C_to_virt = C_to[:, n_occ:]

    U_occ = C_to_occ.transpose(0, 1) @ ovlp @ C_from_occ
    U_virt = C_to_virt.transpose(0, 1) @ ovlp @ C_from_virt
    return U_occ, U_virt

