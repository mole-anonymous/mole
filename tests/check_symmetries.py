from functools import partial
from itertools import chain
from typing import Dict, List, Tuple

import einops
import hydra
import torch
from e3nn import o3
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from scipy.linalg import sqrtm
from torch import Tensor, allclose
from torch.utils.hooks import RemovableHandle
import copy

from egsmole.utils import data_utils, hf_utils, plotting_utils
from egsmole.utils.irrep_utils import convert_layout


torch.manual_seed(41)


class ModelPropertyChecker:
    def __init__(
        self,
        cfg,
        model,
        check_names,
        molecules,
        molecule_pairs,
        construct_artificial_rotation_data=True,
        construct_size_extensivity_data=True,
        dtype=torch.float32,
    ):
        self.cfg = cfg
        data_utils.set_seed(cfg.trainer.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.molecules = molecules
        self.molecule_pairs = molecule_pairs
        self.dtype = dtype
        self.construct_size_extensivity_data = construct_size_extensivity_data
        self.construct_artificial_rotation_data = construct_artificial_rotation_data

        self.rot = o3.rand_matrix()
        # self.rot = torch.eye(3) # for testing

        self.precomputed_data = self._precompute_hf_data(molecules)
        for key in self.precomputed_data:
            for key2 in self.precomputed_data[key]:
                try:
                    self.precomputed_data[key][key2] = self.precomputed_data[key][
                        key2
                    ].to(self.dtype)
                except:
                    pass

        self.precomputed_data_size_extensivity = self._precompute_size_extensivity_data(
            construct_size_extensivity_data
        )
        for i in range(len(self.precomputed_data_size_extensivity)):
            for key in self.precomputed_data_size_extensivity[i]:
                for key2 in self.precomputed_data_size_extensivity[i][key]:
                    try:
                        self.precomputed_data_size_extensivity[i][key][key2] = (
                            self.precomputed_data_size_extensivity[i][key][key2].to(
                                self.dtype
                            )
                        )
                    except:
                        pass
        self.model = model(avg_num_neighbors=4).to(self.device).to(self.dtype)
        self.model.eval()
        self.check_names = check_names

        self.D_in = self.model.irreps_input.D_from_matrix(self.rot).to(self.dtype)
        self.D_hidden = self.model.irreps_hidden.D_from_matrix(self.rot).to(self.dtype)
        self.input_layout = "mul_ir"
        self.hidden_layout = getattr(self.model.projection, "output_layout", "mul_ir")

    def _rotate_features(self, value: Tensor, D: Tensor, irreps, layout: str) -> Tensor:
        if layout == "mul_ir":
            return value @ D.T.to(value.device)
        value_mul = convert_layout(value, irreps, source=layout, target="mul_ir")
        value_mul_rot = value_mul @ D.T.to(value.device)
        return convert_layout(value_mul_rot, irreps, source="mul_ir", target=layout)

    def preprocess_demo(self, mo_embeddings, atom_positions, atom_types, nelec, cfg):

        n_mo, n_atom, _ = mo_embeddings.shape
        n_occ = nelec[0]
        n_vir = n_mo - n_occ

        geo_data, smooth_distance = data_utils.get_geo_data(
            atom_positions,
            atom_types,
            hf_utils.element_to_index,
            n_atom,
            n_mo,
            4.0,
            50,
        )
        geo_data["one_hot"] = geo_data["one_hot"].to(self.dtype)

        t1_ccsd_mask = torch.ones((n_occ, n_vir)).to(self.dtype)
        t2_ccsd_mask = torch.ones((n_occ, n_occ, n_vir, n_vir)).to(self.dtype)

        return {
            "mo_embeddings": mo_embeddings[None, ...].to(
                self.dtype
            ),  # Convert to correct dtype
            "geo_data": geo_data,
            "smooth_distance": smooth_distance[None, ...].to(
                self.dtype
            ),  # Convert to correct dtype
            "t1_mask": t1_ccsd_mask[None, ...].to(
                self.dtype
            ),  # Convert to correct dtype
            "t2_mask": t2_ccsd_mask[None, ...].to(
                self.dtype
            ),  # Convert to correct dtype
            "t1_shape": torch.tensor(
                [[n_occ, n_vir]], dtype=self.dtype
            ),  # Use correct dtype
        }

    def _precompute_size_extensivity_data(self, construct_size_extensivity_data):

        precomputed_data_size_extensivity = []
        for molecules in self.molecule_pairs:
            if construct_size_extensivity_data:
                molecules_tmp = self._precompute_hf_data(molecules)
                mol_name_single = list(molecules_tmp.keys())[0]
                data_single = molecules_tmp[mol_name_single]
                mol_name_combined = list(molecules_tmp.keys())[1]
                data_combined = molecules_tmp[mol_name_combined]

                combined_system_scaffold = torch.zeros_like(data_combined["x"])
                n_mos, n_atoms, _ = data_single["x"].shape
                # combined_system_scaffold[:n_mos, :n_atoms, :] = data_single['x']
                # combined_system_scaffold[n_mos:, n_atoms:, :] = data_single['x']

                # Alternating rows between the two copies
                for i in range(n_mos * 2):  # Assuming combined system has 2*n_mos rows
                    if i % 2 == 0:  # Even rows go to first block
                        combined_system_scaffold[i, :n_atoms, :] = data_single["x"][
                            i // 2, :, :
                        ]
                    else:  # Odd rows go to second block
                        combined_system_scaffold[i, n_atoms:, :] = data_single["x"][
                            i // 2, :, :
                        ]

                data_combined["x"] = combined_system_scaffold
                molecules = {
                    mol_name_single: data_single,
                    mol_name_combined: data_combined,
                }
                precomputed_data_size_extensivity.append(molecules)
            else:
                molecules = self._precompute_hf_data(molecules)
                precomputed_data_size_extensivity.append(molecules)
        return precomputed_data_size_extensivity

    def _precompute_hf_data(self, molecules):
        """Precompute Hartree-Fock data for all molecules."""
        precomputed_data = {}
        for mol_name, mol_string in molecules.items():
            # Parse molecular structure
            nuclei_coords = hf_utils.convert_string_to_numpy(mol_string)

            # Perform HF calculations
            mol, mo_coeff, mo_coeff_localized = hf_utils.calculate_hf_mos(
                mol_string, self.cfg.model.basis_set
            )

            S = mol.intor_symmetric("int1e_ovlp")
            Ssqrtm = torch.tensor(sqrtm(S)).float()
            mo_coeff = Ssqrtm @ mo_coeff
            mo_coeff_localized = Ssqrtm @ mo_coeff_localized

            # Generate atomic and molecular orbital embeddings
            max_n_per_l = hf_utils.get_max_n_per_l_for_basis(
                self.cfg.model.basis_set, self.cfg.model.up_to_element
            )
            atom_type_embedding_per_atom, irrep_string_per_atom = (
                hf_utils.mos_to_irrep_strings(mol)
            )
            (
                mo_embeddings_padded,
                mo_irreps_padded_sorted,
                mo_embeddings_padded_with_atom_idx,
                mo_irreps_padded_sorted_with_atom_idx,
            ) = hf_utils.embed_mos_on_atoms(
                # mo_coeff_localized,
                mo_coeff,
                max_n_per_l,
                irrep_string_per_atom,
                atom_type_embedding_per_atom,
            )

            atom_type = data_utils.get_atom_type(mol_string)

            # do rotation versions:
            rotated_pos = torch.tensor(nuclei_coords).float() @ self.rot.T
            atoms = [line.split()[0] for line in mol_string.split("\n") if line.strip()]
            rotated_mol_string = "\n  ".join(
                f"{atom} {coord[0]} {coord[1]} {coord[2]}"
                for atom, coord in zip(atoms, rotated_pos)
            )
            rotated_mol, rotated_mo_coeff, rotated_mo_coeff_localized = (
                hf_utils.calculate_hf_mos(rotated_mol_string, self.cfg.model.basis_set)
            )

            rotated_S = rotated_mol.intor_symmetric("int1e_ovlp")
            rotated_Ssqrtm = torch.tensor(sqrtm(rotated_S)).float()
            rotated_mo_coeff = rotated_Ssqrtm @ rotated_mo_coeff
            rotated_mo_coeff_localized = rotated_Ssqrtm @ rotated_mo_coeff_localized

            # #### big interjection, super hackie, plz delete me
            D_for_S = hf_utils.get_D_for_S(
                atom_type_embedding_per_atom,
                irrep_string_per_atom,
                mo_coeff.shape[0],
                self.rot,
            )
            # # sigma = mo_coeff.T @ D_for_S.T @ rotated_mo_coeff
            sigma = (
                mo_coeff_localized.T @ D_for_S.T @ rotated_mo_coeff_localized
            )  # no S here, because symm. ortho. AO basis
            sigma = torch.abs(sigma)
            # print(sigma)

            sorted_indices = torch.argsort(sigma, dim=1, descending=True)[:, 0]
            rotated_mo_coeff_localized = rotated_mo_coeff_localized[:, sorted_indices]

            # recalculate sigma just to double check
            # sigma = mo_coeff_localized.T @ D_for_S.T @ rotated_mo_coeff_localized
            # sigma = torch.abs(sigma)
            # sigma_deviation = sigma - torch.eye(sigma.shape[0])
            # sigma_deviation_norm = torch.norm(sigma_deviation, p=2)
            # if sigma_deviation norm > 1e-3:
            #     print("Warning: sigma deviation norm is large!")
            #     print(f"Norm of (sigma - I) between two sets of MOs: {sigma_deviation}")

            # nice plotting, coz why not
            # plt.imshow(sigma.cpu().detach().numpy())
            # plt.colorbar()
            # plt.savefig(f"debugging_sigma_{mol_name}.png")

            (
                rotated_mo_embeddings_padded,
                rotated_mo_irreps_padded_sorted,
                rotated_mo_embeddings_padded_with_atom_idx,
                rotated_mo_irreps_padded_sorted_with_atom_idx,
            ) = hf_utils.embed_mos_on_atoms(
                # rotated_mo_coeff_localized,
                rotated_mo_coeff,
                max_n_per_l,
                irrep_string_per_atom,
                atom_type_embedding_per_atom,
            )

            # Store precomputed data for each molecule
            precomputed_data[mol_name] = {
                "x": torch.tensor(mo_embeddings_padded).float(),
                "rotated_x": torch.tensor(rotated_mo_embeddings_padded).float(),
                "pos": torch.tensor(nuclei_coords).float(),
                "atom_type": atom_type,
                "mol": mol,
            }

        print("Precomputation of HF data completed!")
        return precomputed_data

    def _get_element_to_index(self):
        """Extract unique elements and assign them indices."""
        all_atom_types = []
        for mol_name, mol_string in self.molecules.items():
            atom_types = data_utils.get_atom_type(
                mol_string
            )  # Get atom types from molecule string
            all_atom_types.append(atom_types)

        # Flatten the list of atom types and get unique elements
        unique_elements = sorted(set(chain.from_iterable(all_atom_types)))
        element_to_index = {element: idx for idx, element in enumerate(unique_elements)}
        return element_to_index

    def output_and_intermediates(self, x: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Feed data through the net, store specified in/outputs."""
        intermediates = {}

        # Install hooks on modules whose in/outputs are stored
        handles: List[RemovableHandle] = []

        def store_io(module, inputs: Tuple[Tensor], output: Tensor, name: str):
            """Store the in/output of a module in a dictionary."""
            if f"{name}_in" in layers_to_check or f"{name}_out" in layers_to_check:
                if f"{name}_in" in layers_to_check:
                    intermediates[f"{name}_in"] = inputs[0]
                if f"{name}_out" in layers_to_check:
                    intermediates[f"{name}_out"] = output

        # Collect all layer names from self.check_names
        layers_to_check = set()
        for layers in self.check_names.values():  # Iterate over operation types
            layers_to_check.update(layers.keys())  # Add layer names to check

        # Install hooks for all layers to check
        for layer_name in layers_to_check:
            if layer_name.endswith("_out"):
                base_name = layer_name[:-4]  # Extract base name without '_in'/'_out'
            elif layer_name.endswith("_in"):
                base_name = layer_name[:-3]  # Extract base name without '_in'/'_out'
            else:
                raise ValueError(
                    f"Layer name needs to end with '_in' or '_out' but is: {layer_name}"
                )
            layer = self.model.get_submodule(base_name)
            hook = partial(store_io, name=base_name)
            handles.append(layer.register_forward_hook(hook))

        # Run inference without autograd to avoid storing backward graphs
        with torch.no_grad():
            output = self.model(x)

        # Remove hooks
        for handle in handles:
            handle.remove()

        return output, intermediates

    def check_rotation(self):
        """Perform rotation equivariance/invariance checks for all layers."""
        layers = self.check_names["rotation"]  # Get layers and properties for rotation
        if len(layers) == 0:
            print("No layers to check for rotation!")
            return
        for mol_name, data in self.precomputed_data.items():
            x, rotated_x, pos, atom_type, mol = (
                data["x"],
                data["rotated_x"],
                data["pos"],
                data["atom_type"],
                data["mol"],
            )

            rotated_pos = pos @ self.rot.T.to(self.dtype)
            if self.construct_artificial_rotation_data:
                rotated_x = self._rotate_features(
                    x.to(self.dtype),
                    self.D_in.to(self.dtype),
                    self.model.irreps_input,
                    self.input_layout,
                )

            input = self.preprocess_demo(x, pos, atom_type, mol.nelec, self.cfg)
            rotated_input = self.preprocess_demo(
                rotated_x, rotated_pos, atom_type, mol.nelec, self.cfg
            )

            input = {k: v.to(self.device) for k, v in input.items()}
            rotated_input = {k: v.to(self.device) for k, v in rotated_input.items()}

            f, intermediates = self.output_and_intermediates(input)
            f_rotated, intermediates_rotated = self.output_and_intermediates(
                rotated_input
            )

            all_checks_passed = True

            for layer, property_type in layers.items():
                value_before = intermediates.get(layer)
                value_after = intermediates_rotated.get(layer)

                if value_before is None or value_after is None:
                    print(
                        f"Warning: {layer} not found in intermediates for {mol_name}!"
                    )
                    all_checks_passed = False
                    continue

                if property_type == "equi":  # Equivariance check
                    value_after_transformed = self._rotate_features(
                        value_before.to(self.dtype),
                        self.D_hidden.to(self.dtype),
                        self.model.irreps_hidden,
                        self.hidden_layout,
                    ).to(self.device)
                    check_passed = allclose(
                        torch.abs(value_after),
                        torch.abs(value_after_transformed),
                        rtol=1e-5,
                        atol=1e-2,
                    )

                elif property_type == "in":  # Invariance check
                    check_passed = allclose(
                        torch.abs(value_before),
                        torch.abs(value_after),
                        rtol=1e-5,
                        atol=1e-2,
                    )

                else:
                    print(f"Unknown property type: {property_type} for {layer}")
                    check_passed = False

                print(f"{mol_name} - {layer}: {property_type} Check: {check_passed}")
                if not check_passed:
                    all_checks_passed = False

            if all_checks_passed:
                print(
                    f"All layers passed the {property_type} rotation check for {mol_name}!"
                )
            else:
                print(f"Some layers failed the rotation check for {mol_name}!")

    def check_permutation(self):
        """Perform permutation equivariance/invariance checks for all layers."""
        layers = self.check_names[
            "permutation"
        ]  # Get layers and properties for permutation
        if len(layers) == 0:
            print("No layers to check for permutation!")
            return
        for mol_name, data in self.precomputed_data.items():
            x, pos, atom_type, mol = (
                data["x"],
                data["pos"],
                data["atom_type"],
                data["mol"],
            )

            # Initialize a flag for overall success
            all_checks_passed = True

            for layer, config in layers.items():
                property_type = config["property"]
                dimension = config["dimension"]

                if dimension == "atom":
                    # Permute only the atom dimension
                    atom_perm = torch.randperm(len(pos))  # Random atom permutation
                    permuted_pos = pos[atom_perm]  # Permute positions
                    permuted_x = x[:, atom_perm]  # Permute atoms in x
                    permuted_atom_type = [atom_type[i] for i in atom_perm.tolist()]
                    mo_perm = None  # MO remains unchanged
                elif dimension == "mo":
                    # Permute only the MO dimension
                    n_mo = x.shape[0]
                    n_occ = mol.nelec[0]
                    n_vir = n_mo - n_occ
                    mo_perm_occ = torch.randperm(n_occ)  # Random MO permutation
                    mo_perm_vir = torch.randperm(n_vir)  # Random MO permutation
                    # mo_perm_occ = torch.arange(n_occ)
                    # mo_perm_vir = torch.arange(n_vir)
                    mo_perm = torch.cat([mo_perm_occ, mo_perm_vir + n_occ])
                    permuted_x = x[mo_perm]  # Permute rows (MO dimension) in x
                    permuted_pos = pos  # Atom positions remain unchanged
                    permuted_atom_type = atom_type
                    atom_perm = None  # Atoms remain unchanged
                elif dimension == "both":
                    # Permute both atom and MO dimensions
                    atom_perm = torch.randperm(len(pos))  # Random atom permutation

                    # Permute MO dimension
                    n_mo = x.shape[0]
                    n_occ = mol.nelec[0]
                    n_vir = n_mo - n_occ
                    mo_perm_occ = torch.randperm(n_occ)  # Random MO permutation
                    mo_perm_vir = torch.randperm(n_vir)  # Random MO permutation
                    mo_perm = torch.cat([mo_perm_occ, mo_perm_vir + n_occ])

                    permuted_pos = pos[atom_perm]  # Permute positions
                    permuted_x = x[mo_perm][
                        :, atom_perm
                    ]  # Permute both MO and atom in x
                    permuted_atom_type = [atom_type[i] for i in atom_perm.tolist()]
                else:
                    raise ValueError(f"Unknown dimension for permutation: {dimension}")

                # Preprocess inputs
                input = self.preprocess_demo(x, pos, atom_type, mol.nelec, self.cfg)
                permuted_input = self.preprocess_demo(
                    permuted_x, permuted_pos, permuted_atom_type, mol.nelec, self.cfg
                )

                input = {k: v.to(self.device) for k, v in input.items()}
                permuted_input = {
                    k: v.to(self.device) for k, v in permuted_input.items()
                }

                f, intermediates = self.output_and_intermediates(input)
                f_permuted, intermediates_permuted = self.output_and_intermediates(
                    permuted_input
                )

                value_before = intermediates.get(layer)
                value_after = intermediates_permuted.get(layer)

                if value_before is None or value_after is None:
                    print(
                        f"Warning: {layer} not found in intermediates for {mol_name}!"
                    )
                    all_checks_passed = False
                    continue

                # Perform the appropriate check
                if property_type == "equi":  # Equivariance check
                    if dimension == "atom":
                        atom_perm = atom_perm.to(self.device)
                        permuted_value_before = value_before[:, :, atom_perm]
                    if dimension == "mo":
                        mo_perm = mo_perm.to(self.device)
                        if layer.startswith("t2_readout"):
                            # First permute the second dimension (n_o)
                            temp = value_before[:, mo_perm_occ]
                            # Then permute the second dimension of temp (originally the third dimension of array)
                            temp = temp[:, :, mo_perm_occ]
                            # Then permute the third dimension of temp (originally the fourth dimension of array)
                            temp = temp[:, :, :, mo_perm_vir]
                            # Finally permute the fourth dimension of temp (originally the fifth dimension of array)
                            permuted_value_before = temp[:, :, :, :, mo_perm_vir]
                        else:
                            permuted_value_before = value_before[:, mo_perm]
                    if dimension == "both":
                        if layer.startswith("t2_readout"):
                            # First permute the second dimension (n_o)
                            temp = value_before[:, mo_perm_occ]
                            # Then permute the second dimension of temp (originally the third dimension of array)
                            temp = temp[:, :, mo_perm_occ]
                            # Then permute the third dimension of temp (originally the fourth dimension of array)
                            temp = temp[:, :, :, mo_perm_vir]
                            # Finally permute the fourth dimension of temp (originally the fifth dimension of array)
                            permuted_value_before = temp[:, :, :, :, mo_perm_vir]
                        else:
                            atom_perm, mo_perm = (
                                atom_perm.to(self.device),
                                mo_perm.to(self.device),
                            )
                            permuted_value_before = value_before[:, mo_perm][
                                :, :, atom_perm
                            ]

                    check_passed = allclose(
                        value_after, permuted_value_before, rtol=1e-5, atol=1e-3
                    )

                elif property_type == "in":  # Invariance check
                    check_passed = allclose(
                        value_before, value_after, rtol=1e-5, atol=1e-3
                    )

                else:
                    print(f"Unknown property type: {property_type} for {layer}")
                    check_passed = False

                print(
                    f"{mol_name} - {layer} ({dimension}): {property_type} Check: {check_passed}"
                )
                if not check_passed:
                    all_checks_passed = False

            if all_checks_passed:
                print(f"All layers passed the permutation check for {mol_name}!")
            else:
                print(f"Some layers failed the permutation check for {mol_name}!")

    def check_sign(self):
        """Perform sign equivariance/invariance checks for all layers."""
        layers = self.check_names["sign"]  # Get layers and properties for sign
        if len(layers) == 0:
            print("No layers to check for sign!")
            return
        for mol_name, data in self.precomputed_data.items():
            x, pos, atom_type, mol = (
                data["x"],
                data["pos"],
                data["atom_type"],
                data["mol"],
            )
            n_occ = mol.nelec[0]
            n_vir = x.shape[0] - n_occ
            sign_flip_occ = (
                torch.randint(0, 2, (n_occ,), dtype=torch.float32) * 2 - 1
            ).float()
            sign_flip_vir = (
                torch.randint(0, 2, (n_vir,), dtype=torch.float32) * 2 - 1
            ).float()
            sign_flip = torch.cat([sign_flip_occ, sign_flip_vir])
            flipped_x = x * sign_flip[:, None, None]

            input = self.preprocess_demo(x, pos, atom_type, mol.nelec, self.cfg)
            flipped_input = self.preprocess_demo(
                flipped_x, pos, atom_type, mol.nelec, self.cfg
            )

            input = {k: v.to(self.device) for k, v in input.items()}
            flipped_input = {k: v.to(self.device) for k, v in flipped_input.items()}
            f, intermediates = self.output_and_intermediates(input)
            f_flipped, intermediates_flipped = self.output_and_intermediates(
                flipped_input
            )

            all_checks_passed = True
            sign_flip = sign_flip.to(self.device)
            for layer, property_type in layers.items():
                value_before = intermediates.get(layer)
                value_after = intermediates_flipped.get(layer)

                if value_before is None or value_after is None:
                    print(
                        f"Warning: {layer} not found in intermediates for {mol_name}!"
                    )
                    all_checks_passed = False
                    continue

                if property_type == "equi":  # Equivariance check
                    if layer.startswith("t2_readout"):
                        sign_flip = einops.einsum(
                            sign_flip_occ,
                            sign_flip_occ,
                            sign_flip_vir,
                            sign_flip_vir,
                            "n_occ1, n_occ2, n_vir1, n_vir2 -> n_occ1 n_occ2 n_vir1 n_vir2",
                        )[None]
                        sign_flip = sign_flip.to(self.device)
                        value_after_transformed = value_before * sign_flip
                    else:
                        value_after_transformed = (
                            value_before * sign_flip[None, :, None, None]
                        )
                    check_passed = allclose(
                        value_after, value_after_transformed, rtol=1e-5, atol=1e-3
                    )

                elif property_type == "in":  # Invariance check
                    check_passed = allclose(
                        value_before, value_after, rtol=1e-5, atol=1e-3
                    )

                else:
                    print(f"Unknown property type: {property_type} for {layer}")
                    check_passed = False

                print(f"{mol_name} - {layer}: {property_type} Check: {check_passed}")
                if not check_passed:
                    all_checks_passed = False

            if all_checks_passed:
                print(
                    f"All layers passed the {property_type} sign check for {mol_name}!"
                )
            else:
                print(f"Some layers failed the sign check for {mol_name}!")

    def check_size_extensivity(self):
        """Perform size extensivity checks for all layers."""
        layers = self.check_names[
            "size_extensivity"
        ]  # Get layers and properties for sign
        if len(layers) == 0:
            print("No layers to check for sign!")
            return
        for pair in self.precomputed_data_size_extensivity:
            mol_name_single = list(pair.keys())[0]
            data_single = pair[mol_name_single]
            mol_name_combined = list(pair.keys())[1]
            data_combined = pair[mol_name_combined]

            x_single, pos_single, atom_type_single, mol_single = (
                data_single["x"],
                data_single["pos"],
                data_single["atom_type"],
                data_single["mol"],
            )
            x_combined, pos_combined, atom_type_combined, mol_combined = (
                data_combined["x"],
                data_combined["pos"],
                data_combined["atom_type"],
                data_combined["mol"],
            )

            input_single = self.preprocess_demo(
                x_single, pos_single, atom_type_single, mol_single.nelec, self.cfg
            )
            input_combined = self.preprocess_demo(
                x_combined,
                pos_combined,
                atom_type_combined,
                mol_combined.nelec,
                self.cfg,
            )

            input_single = {k: v.to(self.device) for k, v in input_single.items()}
            input_combined = {k: v.to(self.device) for k, v in input_combined.items()}
            f_single, intermediates_single = self.output_and_intermediates(input_single)
            f_combined, intermediates_combined = self.output_and_intermediates(
                input_combined
            )

            all_checks_passed = True
            for layer, property_type in layers.items():
                value_single = intermediates_single.get(layer)
                value_combined = intermediates_combined.get(layer)

                if value_single is None or value_combined is None:
                    print(
                        f"Warning: {layer} not found in intermediates for {mol_name_single} or {mol_name_combined}!"
                    )
                    all_checks_passed = False

                if layer.startswith("t2_readout"):
                    mo_summary_single = torch.abs(value_single[0]).sum() * 2
                    mo_summary_combined = torch.abs(value_combined[0]).sum()
                    check_passed = allclose(
                        mo_summary_single, mo_summary_combined, rtol=1e-5, atol=1e-3
                    )
                else:
                    mo_summary_single = torch.repeat_interleave(
                        torch.abs(value_single[0]).sum(-1).sum(-1).sort()[0], 2
                    )
                    mo_summary_combined = (
                        torch.abs(value_combined[0]).sum(-1).sum(-1).sort()[0]
                    )
                    check_passed = allclose(
                        mo_summary_single, mo_summary_combined, rtol=1e-5, atol=1e-3
                    )

                print(
                    f"{mol_name_single}/{mol_name_combined} - {layer}: Check: {check_passed}"
                )
                if not check_passed:
                    all_checks_passed = False

            if all_checks_passed:
                print(
                    f"All layers passed the size extensivity check for {mol_name_single}/{mol_name_combined}!"
                )
            else:
                print(
                    f"Some layers failed the size extensivity check for {mol_name_single}/{mol_name_combined}!"
                )

    def check_smoothness(self, dataloader):
        """Check the smoothness of the model output."""
        # Implementation...

    def run_all_checks(self):
        """Run all checks for each operation type."""
        for operation in self.check_names:
            # Dynamically call the corresponding check function
            check_function = getattr(self, f"check_{operation}", None)
            if check_function is None:
                print(f"Unknown operation: {operation}. Skipping...")
                continue

            print(f"\nRunning {operation} check...")
            check_function()


He_string = """
    He  0.  0.  0.
    """
H2O_string = """
    O  0.  0.  0.
    H  0.  1.  0.
    H  1.  0.  0."""
H4O2_far_string = """
    O  0.  0.  0.
    H  0.  1.  0.
    H  1.  0.  0.
    O  0.  0.  1000.
    H  0.  1.  1000.
    H  1.  0.  1000.
    """
H2_string = """
    H  -0.72  0.  0.0
    H  0.  0.  0.0"""
H_string = """
    H  0.  0.  0."""
CO2_string = """
    C  0.  0.  0.
    O  0.  1.  0.
    O  1.  0.  0."""
Ethanol_string = """
    C  0.  0.  0.
    H  0.  0.  2.5
    O  0.  1.  0.
    H  0.  0.  -0.5
    H  1.  0.  1.5
    C  0.  0.  1.5
    H  -1.  0.  1.5
    H  0.  1.  1.5
    H  0.  -1.  1.5"""
# Ethanol_string = """
#   C   -1.2210390   -0.0924309    0.0155052
#   C    0.1622168    0.5449901   -0.0135885
#   O    1.1530669   -0.4414931   -0.1096159
#   H   -1.9970699    0.6997397    0.0715620
#   H   -1.3172890   -0.7537893    0.9024775
#   H   -1.3826150   -0.6916141   -0.9055673
#   H    0.3222050    1.1715458    0.8932152
#   H    0.2401949    1.2135159   -0.8967827
#   H    1.2629717   -0.8228083    0.8005226
#   """
# Ethanol_string = """
#   C   -1.2210390   -0.0924309    0.0155052
#   C    0.1622168    0.5449901   -0.0135885
#   O    1.1530669   -0.4414931   -0.1096159
#   H   -1.9970699    0.6997397    0.0715620
#   H   -1.3172890   -0.7537893    0.9024775
#   H   -1.3826150   -0.6916141   -0.9055673
#   H    0.3222050    1.1715458    0.8932152
#   H    0.2401949    1.2135159   -0.8967827
#   H    1.2629717   -0.8228083    0.8005226
#   """
Ethanol_far_string = """
    C  0.  0.  0.
    H  0.  0.  2.5
    O  0.  1.  0.
    H  0.  0.  -0.5
    H  1.  0.  1.5
    C  0.  0.  1.5
    H  -1.  0.  1.5
    H  0.  1.  1.5
    H  0.  -1.  1.5
    C  1000.  0.  0.
    H  1000.  0.  2.5
    O  1000.  1.  0.
    H  1000.  0.  -0.5
    H  1001.  0.  1.5
    C  1000.  0.  1.5
    H  999.  0.  1.5
    H  1000.  1.  1.5
    H  1000.  -1.  1.5
    """
LiH_string = f"""
    Li  {0.0 - 100}  0.  0.
    H  {3.0141132 - 100} 0.0 0.0 
    """
LiH_string2 = f"""
    Li  {0.0 + 100}  0.  0.
    H  {3.0141132 + 100} 0.0 0.0 
    """
LiH_far_string = """
    Li  0.  0.  0.
    H  15.0  0.  0.0 
    """
H4_string = """
    H -.72 0. 0.
    H 0. 0. 0.
    H 1.72 0. 0.
    H 2.44 0. 0.
    """
H4_far_string = """
    H -.72 0. 0.
    H 0. 0. 0.
    H 60.72 0. 0.
    H 61.44 0. 0.
    """
Li2H2_far_string = f"""
    Li  {0.0 - 100}  0.  0.
    H  {3.0141132 - 100}  0.  0.0 
    Li  {0.0 + 100.0}  0.  0.
    H  {3.0141132 + 100}  0.  0.0 
    """


@hydra.main(
    version_base="1.3.2", config_path="../configs", config_name="check_symmetry_default"
)
def main(cfg: DictConfig):
    cfg.model.basis_set = "def2-svp"
    model = instantiate(cfg.model)

    # Syntax to get in between layer outputs, for example:
    # 'projection.bignn_out': "equi",
    # 'projection.norm2_out': "equi",
    # 'projection_out': "equi",
    # "readout_out": "in",
    molecules = {
        # "H2O": H2O_string,
        "Ethanol": Ethanol_string,
        # "H2": H2_string,
        # "CO2": CO2_string,
        # "LiH": LiH_string,
    }
    molecule_pairs = [
        # {
        #     "H2": H2_string,
        #     "H4_far": H4_far_string,
        # },
        # {
        #     "LiH": LiH_string,
        #     "Li2H2_far_string": Li2H2_far_string,
        # },
        # {
        #     "H2O": H2O_string,
        #     "H4O2_far": H4O2_far_string,
        # },
        # {
        #     "Ethanol": Ethanol_string,
        #     "Ethanol_far": Ethanol_far_string,
        # },
        {
            "Ethanol": Ethanol_string,
            "Ethanol_far": Ethanol_far_string,
        },
    ]

    check_names = {
        "rotation": {
            "embedding_out": "equi",
            "layers.0.norm1_out": "equi",
            "layers.0.gnn_out": "equi",
            "layers.0.norm2_in": "equi",
            "layers.0.norm2_out": "equi",
            # "layers.0_out": "equi",
            "layers.1.norm1_in": "equi",
            "layers.1.norm1_out": "equi",
            "layers.1.gnn_out": "equi",
            "layers.1.norm2_in": "equi",
            "layers.1.norm2_out": "equi",
            "layers.1_out": "equi",
            "layers.2.norm1_in": "equi",
            "layers.2.norm1_out": "equi",
            "layers.2.gnn_out": "equi",
            "layers.2.norm2_in": "equi",
            "layers.2.norm2_out": "equi",
            "layers.2_out": "equi",
            "layers.3_out": "equi",
            "projection_out": "equi",
            "t2_readout_out": "in",
        },
        "permutation": {
            # "embedding_out": {"property": "equi", "dimension": "mo"},
            # 'layers.0.norm1_in': {"property": "equi", "dimension": "atom"},
            "layers.0.norm1_out": {"property": "equi", "dimension": "atom"},
            "layers.0.attention_out": {"property": "equi", "dimension": "atom"},
            "layers.0.norm2_in": {"property": "equi", "dimension": "atom"},
            "layers.0.norm2_out": {"property": "equi", "dimension": "atom"},
            "layers.0_out": {"property": "equi", "dimension": "atom"},
            "layers.1.norm1_out": {"property": "equi", "dimension": "atom"},
            "layers.1.norm2_in": {"property": "equi", "dimension": "atom"},
            "layers.1.norm2_out": {"property": "equi", "dimension": "atom"},
            "layers.1_out": {"property": "equi", "dimension": "atom"},
            "layers.2_out": {"property": "equi", "dimension": "atom"},
            "layers.3.norm1_in": {"property": "equi", "dimension": "atom"},
            "layers.3.norm1_out": {"property": "equi", "dimension": "atom"},
            "layers.3.attention_out": {"property": "equi", "dimension": "atom"},
            "layers.3.norm2_in": {"property": "equi", "dimension": "atom"},
            "layers.3.norm2_out": {"property": "equi", "dimension": "atom"},
            "layers.3_out": {"property": "equi", "dimension": "atom"},
            "projection_out": {"property": "equi", "dimension": "atom"},
            "t2_readout_out": {"property": "equi", "dimension": "both"},
        },
        "sign": {
            "embedding_out": "equi",
            "layers.0.attention_out": "equi",
            "layers.1.attention_out": "equi",
            "layers.2.attention_out": "equi",
            "layers.3.attention_out": "equi",
            "projection_out": "equi",
            "t2_readout_out": "equi",
        },
        "size_extensivity": {
            # "embedding_out": "equi",
            # 'layers.0.norm1_out': "equi",
            # # 'layers.0.attention_out': "equi",
            # "layers.0_out": "equi",
            "layers.1.norm1_out": "equi",
            "layers.1_out": "equi",
            "projection_out": "equi",
            "t2_readout_out": "in",
        },
    }

    checker = ModelPropertyChecker(
        cfg,
        model,
        check_names,
        molecules,
        molecule_pairs,
        construct_artificial_rotation_data=True,
        construct_size_extensivity_data=True,
        dtype=torch.float32,
    )
    checker.run_all_checks()


if __name__ == "__main__":
    # cfg = OmegaConf.load(f"configs/tiny_test_model.yaml")
    main()
