import os
import re

import h5py
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torch_geometric.data import Batch
from tqdm import tqdm
from torch_cluster import radius_graph


from egsmole.dataset.MODataprep import MODataprep
from egsmole.utils import data_utils
from egsmole.utils.hf_utils import element_to_index as element_to_index_default
import json
from pathlib import Path

class MODataset(Dataset):
    def __init__(
        self,
        dataset_path: Path,
        max_radius: float = 4,
        max_n_neighbors: int = 32,
        dtype: str = "float32",
        compute_localized: bool = True,
        compute_orthogonal: bool = True,
        compute_integral: bool = True,
        use_frozen_cores: bool = True,
        target_normalization: str = "std",
        mo_type: str = "canonical_original",
        **args, #TODO: remove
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
        self.element_to_index = element_to_index_default
        self.max_radius = max_radius
        self.max_n_neighbors = max_n_neighbors
        self.target_normalization = target_normalization
        self.dataset_path = dataset_path
        self.dtype = getattr(torch, dtype)

        self.compute_integral = compute_integral
        self.use_frozen_cores = use_frozen_cores
        self.compute_localized = compute_localized
        self.compute_orthogonal = compute_orthogonal

        self.mo_type = mo_type
        self.mo_prefix = self.mo_type.split("_")[0]

        self.data_dir_prefix = "data_"
        self.directory_indices = [
            idx for idx in sorted(
                int(d.split("_")[1])
                for d in os.listdir(self.dataset_path)
                if os.path.isdir(os.path.join(self.dataset_path, d))
                and d.startswith("data_")
            )
        ]
        self.n_files = len(self.directory_indices)
        if self.n_files == 0:
            raise ValueError(f"No data directories found in {self.dataset_path} with prefix {self.data_dir_prefix}.")

        # Define the statistics to load
        stats_to_load = {
            "t1_ccsd": f"t1_ccsd_{self.mo_prefix}",
            "t2_ccsd": f"t2_ccsd_{self.mo_prefix}",
            "t2_ccsd_log": f"t2_ccsd_{self.mo_prefix}_log",
            "t2_diff": f"t2_diff_{self.mo_prefix}",
            "t2_diff_log": f"t2_diff_{self.mo_prefix}_log",
        }
        stats = json.load(open(f"{self.dataset_path}/stats.json", "r"))
        # loaded_stats = {key: torch.load(path, weights_only=True) for key, path in stats_to_load.items()}
        loaded_stats = {key: torch.tensor(stats[original_key]) for key, original_key in stats_to_load.items()}
        normalization_options = {
            key: {
                None: (0, 1),
                "None": (0, 1),
                "none": (0, 1),
                "std": (values[0], torch.sqrt(values[1])),
                "var": (values[0], values[1]),
                "max_min": (values[0], values[2]),
                "lap_var": (values[0], values[3]),
            }
            for key, values in loaded_stats.items()
        }

        # Apply normalization settings for each statistic
        self.t1_ccsd_mean, self.t1_ccsd_scale = normalization_options["t1_ccsd"].get(
            self.target_normalization, (0, 1)
        )
        self.t2_ccsd_mean, self.t2_ccsd_scale = normalization_options["t2_ccsd"].get(
            self.target_normalization, (0, 1)
        )
        self.t2_ccsd_log_mean, self.t2_ccsd_log_scale = normalization_options[
            "t2_ccsd_log"
        ].get(self.target_normalization, (0, 1))
        self.t2_diff_mean, self.t2_diff_scale = normalization_options["t2_diff"].get(
            self.target_normalization, (0, 1)
        )
        self.t2_diff_log_mean, self.t2_diff_log_scale = normalization_options[
            "t2_diff_log"
        ].get(self.target_normalization, (0, 1))

        # Meta bounds are loaded anyway, until we figure out what's going on.
        meta = json.load(open(f"{self.dataset_path}/meta.json", "r"))
        self.max_n_atom = meta["max_n_atom"]
        self.max_n_oc = meta["max_n_oc"]
        self.max_n_vi = meta["max_n_vi"]
        self.min_n_ce = meta["min_n_ce"]

        ce_tag = "_fc" if self.use_frozen_cores else ""
        self.batch_data = {
            "mo_embeddings": f"mo_embeddings_{self.mo_type}",
            "mo_energies": "mo_energies",
            "n_core_electrons": "n_core_electrons",
            "atom_type": "atom_type",
            "atom_positions": "atom_positions",
            "t1_ccsd": f"t1_ccsd_{self.mo_prefix}",
            # "t1_shape": "t1_shape",
            "t2_ccsd": f"t2_ccsd_{self.mo_prefix}",
            "t2_mp2": f"t2_mp2_{self.mo_prefix}",
            # "t2_shape": "t2_shape",
            "e_corr_mp2": f"e_corr_mp2{ce_tag}",
            "e_corr_ccsd": f"e_corr_ccsd{ce_tag}",
        }
        if compute_integral:
            self.batch_data.update({
                "integral_2p": f"integral_2p_{self.mo_prefix}",
            })
        self.data_files = ['molecule_data.pt']
        if self.compute_localized:
            self.data_files.append("localized.pt")
        else:
            self.data_files.append("canonical.pt")

    def __len__(self):
        return self.n_files

    def __getitem__(self, idx):
        # Support both int indexing and slicing.
        if isinstance(idx, int):
            folder: Path = Path(os.path.join(self.dataset_path, f"{self.data_dir_prefix}{self.directory_indices[idx]}"))

            # Load data from files dynamically
            data = {}
            for file in self.data_files:
                subdata: dict = torch.load(os.path.join(folder, file), weights_only=True, map_location="cpu")
                for subdatakey in subdata.keys():
                    for key2, value2 in self.batch_data.items():
                        if value2 == subdatakey:
                            data[key2] = subdata[subdatakey]

            """
            data = {'mo_embeddings': None,    # (n_max_mo[n_mo], n_atom, n_feature) -> (n_max_mo - n_min_ce[n_mo - n_ce], ...)
                    'mo_energies': None,    # (n_max_mo[n_mo], ) -> (n_max_mo - n_min_ce[n_mo - n_ce], )
                    'n_core_electrons': None,
                    'smooth_distance': None,
                    'geo_data': None,

                    't1_ccsd': None,    # (n_max_oc[n_oc], n_max_vi) -> (n_max_oc - n_min_ce[n_oc - n_ce], n_max_vi)
                    't1_shape': None,    # n_oc, n_vi -> (n_oc - n_ce), n_vi

                    't2_ccsd': None,    # (n_oc - n_core_e, n_oc - n_core_e, n_vi, n_vi)
                    't2_mp2': None,    # (n_oc - n_core_e, n_oc - n_core_e, n_vi, n_vi)
                    't2_diff': None,    # (n_oc - n_core_e, n_oc - n_core_e, n_vi, n_vi)
                    't2_shape': None,    # (4,)

                    't1_ccsd_norm1': None,    # (n_oc - n_core_e, n_vi)
                    't2_ccsd_norm1': None,    # (n_oc - n_core_e, n_oc - n_core_e, n_vi, n_vi)
                    't2_diff_norm1': None,    # (n_oc - n_core_e, n_oc - n_core_e, n_vi, n_vi)

                    'e_corr_mp2': None,    # ()
                    'e_corr_ccsd': None,    # ()

                    'integral_1p': None,    # (n_mo - n_core_e, n_mo - n_core_e)
                    'integral_2p': None,    # (n_oc - n_core_e, n_vi, n_oc - n_core_e, n_vi)
                    }
            """
            # Load core electrons info
            n_core_electrons = 0
            if self.use_frozen_cores:
                n_core_electrons = data["n_core_electrons"]
            # Apply core electron removal
            for key in ["mo_embeddings", "mo_energies", "t1_ccsd"]:
                data[key] = data[key][n_core_electrons:]

            for key in ["t2_ccsd", "t2_mp2"]:
                data[key] = data[key][n_core_electrons:, n_core_electrons:]

            # Slice integrals if requested (2p only)
            if self.compute_integral and "integral_2p" in data:
                data["integral_2p"] = data["integral_2p"][
                    n_core_electrons:, :, n_core_electrons:, :
                ]

            for k, v in data.items():
                if isinstance(v, torch.Tensor):
                    if v.dtype == torch.float32 and self.dtype != torch.float32:
                        data[k] = v.to(dtype=self.dtype)


            # Compute geometric data
            data["geo_data"], data["smooth_distance"] = data_utils.get_geo_data(
                data['atom_positions'],
                data['atom_type'],
                self.element_to_index,
                data["mo_embeddings"].shape[0],
                self.max_radius,
                self.max_n_neighbors,
            )

            # Convert all tensors in geo_data to float64
            for k, v in data["geo_data"].items():
                if isinstance(v, torch.Tensor):
                    if v.dtype == torch.float32 and self.dtype != torch.float32:
                        data["geo_data"][k] = v.to(dtype=self.dtype)


            return data

        elif isinstance(idx, slice):
            return Subset(self, list(range(*idx.indices(len(self)))))

        elif isinstance(idx, (list, tuple)):
            return Subset(self, list(idx))

        else:
            raise TypeError("Invalid argument type.")

    def custom_collate_fn(self, batch):
        """
        Automatically batch and stack each key in the sample dictionary.
        Special treatment is given to the 'geo_data' field which is a PyG Data object.
        """
        collated_batch = {}
        for key in batch[0]:
            if key == "geo_data":
                # Use PyG batching for graph data
                collated_batch[key] = Batch.from_data_list(
                    [sample[key] for sample in batch]
                )
            elif isinstance(batch[0][key], torch.Tensor):
                tensors = [sample[key] for sample in batch]
                try:
                    collated_batch[key] = torch.stack(tensors, dim=0)
                except RuntimeError:
                    shapes = [tuple(t.shape) for t in tensors]
                    raise RuntimeError(
                        f"Cannot stack key '{key}' with shapes={shapes}. "
                        "This dataset uses variable-sized tensors; use batch_size=1 or add a padding strategy."
                    )
            else:
                # For non‑tensor items (like lists) simply collate them into a new list.
                collated_batch[key] = [sample[key] for sample in batch]
        return collated_batch
        # return batch
    

    def compute_avg_n_neighbors(self, indices=None):
        print(f"Computing average number of neighbors..")
        avg_n_neighbors = []
        # If indices not provided, use the entire dataset
        if indices is None:
            indices_iter = range(len(self))
        else:
            # Support list, tensor, numpy arrays
            if isinstance(indices, torch.Tensor):
                indices_iter = indices.tolist()
            else:
                indices_iter = list(indices)
        
        for idx in tqdm(indices_iter):
            folder: Path = Path(os.path.join(self.dataset_path, f"{self.data_dir_prefix}{self.directory_indices[idx]}"))
            molecule_data: dict = torch.load(os.path.join(folder, "molecule_data.pt"), weights_only=True)
            edge_src, edge_dst = radius_graph(
                molecule_data["atom_positions"], self.max_radius, max_num_neighbors=self.max_n_neighbors
            )

            avg_n_neighbors.append(torch.unique(edge_dst, return_counts=True)[1].to(dtype=torch.float).mean())

        return torch.tensor(avg_n_neighbors).mean().item()
