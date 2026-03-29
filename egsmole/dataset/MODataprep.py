import os
from pyscf import gto

import torch
from tqdm import tqdm
from typing import List, Tuple  # typing aids

from egsmole.utils import data_utils, hf_utils, chkfile_utils
from egsmole.utils.hf_utils import element_to_index as element_to_index_default
from egsmole.utils.typedefs import Molecule
from egsmole.utils.data_utils import DataHolder, DataHolderOnlineStats
import json

class MODataprep:
    def __init__(
        self,
        basis_set: str,
        data_type: str = "ccsd",
        dataset_path: str = "None",
        xyz_path: str = "None",
        dtype: str = "float32",
        compute_localized: bool = True,
        compute_orthogonal: bool = True,
        compute_integral: bool = True,
        up_to_element: str = "S",
    ):
        # mo_type='canonical_original', 'canonical_orthogonal', 'localized_original', 'localized_orthogonal'
        """
        'mo_embeddings' - mo_embeddings_padded - (n_mo, n_atom, n_f)
        'smooth_distance' - smooth_distance - (n_atom, n_atom)

        'geo_data' -
            -- 'pos' - pos_broadcast - (n_mo*n_atom, 3)
            -- 'edge_index' - edge_index_broadcast - (n_edge, 2)
            -- 'length' - edge_lengths_broadcast - (n_edge, )
            -- 'vector' - vector - (n_edge, 3)
            -- 'one_hot' - one_hot_encodings_broadcast - (n_mo*n_atom, n_element)
            -- 'edge_index_loop' - edge_index_loop_broadcast - (n_edge, 2)
            -- 'length_loop' - edge_lengths_loop_broadcast - (n_edge, )
            -- 'vector_loop' - vector_loop - (n_edge, 3)

        't2_mp2' - t2_mp2_padded - (n_oc, n_oc, n_vi, n_vi)
        't1_ccsd' - t1_ccsd_padded - (n_oc, n_vi)
        't2_ccsd' - t2-ccsd_padded - (n_oc, n_oc, n_vi, n_vi)
        """

        self.basis_set = basis_set
        self.data_type = data_type
        self.element_to_index = element_to_index_default

        self.dataset_path = dataset_path
        if self.dataset_path is None:
            raise ValueError("dataset_path must be provided")
        elif not os.path.isdir(self.dataset_path):
            raise ValueError(f"Provided dataset_path '{self.dataset_path}' is not a valid directory.")
            
        self.xyz_path = xyz_path
        self.dtype = getattr(torch, dtype)

        self.compute_integral = compute_integral
        self.compute_localized = compute_localized
        self.compute_orthogonal = compute_orthogonal
        self.up_to_element = up_to_element
        if up_to_element is not None and up_to_element in hf_utils.SYMBOL_TO_Z:
            self.max_element = up_to_element
        else:
            raise ValueError(f"Provided up_to_element '{up_to_element}' is not recognized.")

    def _is_preprocessed(
            self,
            mol_list: list[Molecule],
            selected_indices: list[int]
        ):
        required_dirs = [f"data_{idx}" for idx in selected_indices]
        if not all(os.path.isdir(os.path.join(self.dataset_path, d)) for d in required_dirs):
            return False

        data_folders = [
            d for d in os.scandir(os.path.join(self.dataset_path, "processed_data"))
            if d.is_dir() and d.name.startswith("data_")
        ]

        # Use selected_indices count, not self.file_list
        expected_n_indices = len(selected_indices)
        expected_n_xyz = len(mol_list)
        assert expected_n_indices <= expected_n_xyz, "Selected indices cannot exceed total number of molecules in XYZ file."
        expected = expected_n_indices  # we expect one processed folder per selected index
        if expected == 0:
            return False
        if len(data_folders) != expected:
            return False
        return True

    def _load_xyz_and_indices(self) -> Tuple[list[Molecule], List[int]]:
        mol_list = data_utils.load_xyz_from_xyz_traj(self.xyz_path)
        expected_selected_indices_path: str = os.path.join(self.dataset_path, "selected_indices.txt")
        if not os.path.isfile(expected_selected_indices_path):
            selected_indices: list[int] = list(range(len(mol_list)))
        else:
            with open(expected_selected_indices_path, "r") as f:
                selected_indices: list[int] = list(int(line.strip()) for line in f if line.strip().isdigit())

        return mol_list, selected_indices

    def _preprocess_mol_list(
            self, 
            mol_list: list[Molecule], 
        ) -> dict:
        ## we need to find max_n_oc, max_n_vi, max_n_atom, min_n_ce across the dataset
        ## we also need to find the largest atom used
        max_n_oc = 0
        max_n_vi = 0
        max_n_atom = 0
        min_n_ce = int(1e9)
        max_at_num = 1
        for mol in tqdm(mol_list, desc="First pass to determine dataset metadata", total=len(mol_list)):
            mymol: gto.Mole = gto.M(atom=mol, unit="Angstrom", basis=self.basis_set)
            n_oc = mymol.nelectron // 2 # assume restricted
            n_vi = mymol.nao - n_oc # assumes no ECP, no 
            n_atom = mymol.natm
            n_core_electrons = hf_utils.get_core_electrons(mymol)
            max_n_oc = max(max_n_oc, n_oc)
            max_n_vi = max(max_n_vi, n_vi)
            max_n_atom = max(max_n_atom, n_atom)
            min_n_ce = min(min_n_ce, n_core_electrons)
            for atom, coord in mol:
                max_at_num = max(max_at_num, hf_utils.SYMBOL_TO_Z[atom])

        if self.up_to_element is not None:
            up_to_element_at_num = hf_utils.SYMBOL_TO_Z[self.up_to_element]
            max_at_num = max(max_at_num, up_to_element_at_num)    

        max_element = hf_utils.Z_TO_SYMBOL[max_at_num]
        
        self.max_n_per_l = hf_utils.get_max_n_per_l_for_basis(
            self.basis_set, max_element
        )
        meta = {
            "max_n_oc": max_n_oc,
            "max_n_vi": max_n_vi,
            "max_n_atom": max_n_atom,
            "min_n_ce": min_n_ce,
            "max_element": max_element,
        }
        return meta

    def _dump_meta(self, meta):
        meta_path = os.path.join(self.dataset_path, "meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=4)

    def _process_and_save(
            self, 
            mol_list: list[Molecule], 
            selected_indices: list[int]
        ) -> None:
        
        stats_bundle = DataHolderOnlineStats(
            dtype=self.dtype,
            compute_localized=getattr(self, "compute_localized", True),
        )
        
        print("Second pass to process and save data")
        for mol, idx in tqdm(zip(mol_list, selected_indices), desc="Processing and saving data", total=len(mol_list)):
            this_data_dir = os.path.join(self.dataset_path, f"data_{idx}")
            os.makedirs(this_data_dir, exist_ok=True)
            chk_file_path = os.path.join(this_data_dir, f"mol_{idx}.chk")
            mf_block, mp2_block, ccsd_block = chkfile_utils.calculate_all(
                mol, 
                basis=self.basis_set,
                localize_flag=self.compute_localized,
                out_file=chk_file_path,
                MAX_MEM=80000,
                dummy_cc_data=False,
            )
            if mf_block is None or mp2_block is None or ccsd_block is None:
                print(f"Warning: Skipping molecule at index {idx} due to failed calculation.")
                continue

            dh: DataHolder = DataHolder.from_blocks(
                mf_block,
                mp2_block,
                ccsd_block,
                compute_localized=self.compute_localized,
                compute_orthogonal=self.compute_orthogonal,
                compute_integral=self.compute_integral,
                max_n_per_l=self.max_n_per_l,
                dtype=self.dtype,
                device="cuda",
            )

            stats_bundle.update(dh)

            dh.save_to_dir(this_data_dir)

        print("Test data preparation complete. DataHolder stats:")
        stats = stats_bundle.dump(dataset_path=self.dataset_path, verbose=True)

        print("Preprocessing and saving complete.")

    def run(self):
        os.makedirs(self.dataset_path, exist_ok=True)

        mol_list, selected_indices = self._load_xyz_and_indices()

        if not self._is_preprocessed(mol_list, selected_indices):
            print("Preprocessing data...")
            metadata = self._preprocess_mol_list(mol_list)
            self._dump_meta(metadata)
            print("Metadata dumped. Starting processing and saving of data...")
            self._process_and_save(mol_list, selected_indices)
        else:
            print("Data already preprocessed.")

