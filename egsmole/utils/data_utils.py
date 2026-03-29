import random
from typing import Tuple, List, Optional, Any, Dict, ClassVar

import einops
import numpy as np
import torch
from e3nn.math import soft_unit_step
from torch_cluster import radius_graph
from torch_geometric.data import Data
from scipy.linalg import sqrtm
from dataclasses import dataclass, field
import os

from egsmole.utils.typedefs import Atom, Molecule, OOVV, OV, C_MAT, MOL
from egsmole.utils import cc_utils, hf_utils
import json
from egsmole.utils.hf_utils import SYMBOL_TO_Z, Z_TO_SYMBOL

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ---- Top-level Helpers ----
def _safe_dtype_eps(dt: torch.dtype):
    try:
        return torch.finfo(dt).tiny
    except Exception:
        return 1e-12


def _dtype_to_name(dt: torch.dtype) -> str:
    # torch.float32 -> "float32" (stable for getattr(torch, ...))
    name = str(dt)
    return name.replace("torch.", "")


def _dtype_from_name(name: str) -> torch.dtype:
    # accepts "float32" or "torch.float32"
    n = str(name).replace("torch.", "")
    return getattr(torch, n)


def to_jsonable(obj):
    """Recursively convert common metric types (tensors/ndarrays/scalars) to JSON-serializable structures."""
    try:
        import torch as _torch
    except Exception:
        _torch = None
    if _torch is not None and isinstance(obj, _torch.Tensor):
        if obj.numel() == 1:
            return obj.detach().cpu().item()
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj

# ---- Data container ----

@dataclass
class DataHolder:
    # NOTE: This container is only for processing + dumping.
    # It intentionally contains only fields listed in DATA_TO_SAVE.

    DATA_TO_SAVE: ClassVar[Dict[str, List[str]]] = {
        "molecule_data": [
            "atom_type",
            "n_core_electrons",
            "atom_positions",
            "mo_energies",
            "e_corr_mp2",
            "e_corr_mp2_fc",
            "e_corr_ccsd",
            "e_corr_ccsd_fc",
        ],
        "canonical": [
            "t1_ccsd_canonical",
            "t2_ccsd_canonical",
            "t2_mp2_canonical",
            "integral_2p_canonical",
            "mo_embeddings_canonical_original",
            "mo_embeddings_canonical_orthogonal",
        ],
        "localized": [
            "t1_ccsd_localized",
            "t2_ccsd_localized",
            "t2_mp2_localized",
            "integral_2p_localized",
            "mo_embeddings_localized_original",
            "mo_embeddings_localized_orthogonal",
        ],
    }

    # molecule_data
    atom_type: torch.Tensor = field(default=None)
    n_core_electrons: torch.Tensor = field(default=None)
    atom_positions: torch.Tensor = field(default=None)
    mo_energies: torch.Tensor = field(default=None)
    e_corr_mp2: torch.Tensor = field(default=None)
    e_corr_mp2_fc: Optional[torch.Tensor] = field(default=None)
    e_corr_ccsd: torch.Tensor = field(default=None)
    e_corr_ccsd_fc: Optional[torch.Tensor] = field(default=None)

    # canonical
    t1_ccsd_canonical: torch.Tensor = field(default=None)
    t2_ccsd_canonical: torch.Tensor = field(default=None)
    t2_mp2_canonical: torch.Tensor = field(default=None)
    integral_2p_canonical: Optional[torch.Tensor] = field(default=None)
    mo_embeddings_canonical_original: torch.Tensor = field(default=None)
    mo_embeddings_canonical_orthogonal: Optional[torch.Tensor] = field(default=None)

    # localized
    t1_ccsd_localized: Optional[torch.Tensor] = field(default=None)
    t2_ccsd_localized: Optional[torch.Tensor] = field(default=None)
    t2_mp2_localized: Optional[torch.Tensor] = field(default=None)
    integral_2p_localized: Optional[torch.Tensor] = field(default=None)
    mo_embeddings_localized_original: Optional[torch.Tensor] = field(default=None)
    mo_embeddings_localized_orthogonal: Optional[torch.Tensor] = field(default=None)

    @classmethod
    def from_blocks(
        cls,
        mf_block,
        mp2_block,
        ccsd_block,
        compute_localized: bool,
        compute_orthogonal: bool,
        compute_integral: bool,
        max_n_per_l,
        dtype: torch.dtype,
        device: str = "cuda",
    ) -> "DataHolder":

        mf = mf_block["mf"]
        # Load molecule information using PySCF
        mol: MOL = mf.mol
        atom_type = [mol.atom_symbol(i) for i in range(mol.natm)]
        atom_type = torch.tensor([SYMBOL_TO_Z[s] for s in atom_type], dtype=torch.long, device=device)
        coords = mol.atom_coords(unit="Angstrom")

        # Convert atom types and coordinates to PyTorch tensors
        atom_positions = torch.tensor(coords, dtype=dtype, device=device)
        n_core_electrons_int = int(hf_utils.get_core_electrons(mol))
        n_core_electrons_t = torch.tensor(
            n_core_electrons_int, dtype=torch.int32, device=device
        )

        # Read data from blocks and convert to tensors
        mo_coeff = torch.tensor(mf.mo_coeff, dtype=dtype, device=device)
        mo_energies = torch.tensor(mf.mo_energy, dtype=dtype, device=device)
        e_corr_mp2 = torch.tensor(mp2_block["e_corr"], dtype=dtype, device=device)
        e_corr_ccsd = torch.tensor(ccsd_block["e_corr"], dtype=dtype, device=device)

        mo_coeff_loc = None
        mo_orthog = None
        mo_loc_orthog = None

        ovlp_t = None
        s_half_t = None
        if compute_localized or compute_orthogonal:
            ovlp = mol.intor_symmetric("int1e_ovlp")
            ovlp_t = torch.tensor(ovlp, dtype=dtype, device=device)

        if compute_orthogonal:
            # sqrtm may return complex due to numerical issues; take real part safely
            s_half = np.real(sqrtm(ovlp))
            s_half_t = torch.tensor(s_half, dtype=dtype, device=device)
            mo_orthog = s_half_t @ mo_coeff

        if compute_localized:
            mo_coeff_loc = torch.tensor(
                mf_block["mo_coeff_loc"], dtype=dtype, device=device
            )
            if compute_orthogonal:
                mo_loc_orthog = s_half_t @ mo_coeff_loc

        # now to the big tensors: t1, t2, integrals
        # (avoid mutating caller-provided blocks)
        t1_ccsd = torch.as_tensor(ccsd_block["t1"], dtype=dtype, device=device)
        t2_ccsd = torch.as_tensor(ccsd_block["t2"], dtype=dtype, device=device)
        t2_mp2 = torch.as_tensor(mp2_block["t2"], dtype=dtype, device=device)

        t1_ccsd_loc = None
        t2_ccsd_loc = None
        t2_mp2_loc = None
        integral_2p_canonical = None
        integral_2p_localized = None

        if compute_localized:
            t2_ccsd_loc, t1_ccsd_loc = cc_utils.transform_t2_tensor(
                mol,
                t2_ccsd,
                mo_coeff,
                mo_coeff_loc,
                t1_ccsd.shape[0],
                ovlp=ovlp_t,
                t1=t1_ccsd,
            )
            t2_mp2_loc = cc_utils.transform_t2_tensor(
                mol,
                t2_mp2,
                mo_coeff,
                mo_coeff_loc,
                t1_ccsd.shape[0],
                ovlp=ovlp_t,
            )

            if compute_integral:
                _, integral_2p_canonical, integral_2p_localized = (
                    cc_utils.get_integrals(
                        mol,
                        mo_coeff=mo_coeff,
                        n_occ=t1_ccsd.shape[0],
                        mo_coeff_localized=mo_coeff_loc,
                    )
                )
        else:
            if compute_integral:
                _, integral_2p_canonical = cc_utils.get_integrals(
                    mol, mo_coeff, n_occ=t1_ccsd.shape[0]
                )

        if compute_integral:
            # Ensure tensors on the requested device/dtype if cc_utils returns numpy arrays
            if integral_2p_canonical is not None:
                integral_2p_canonical = torch.as_tensor(
                    integral_2p_canonical, dtype=dtype, device=device
                )
            if integral_2p_localized is not None:
                integral_2p_localized = torch.as_tensor(
                    integral_2p_localized, dtype=dtype, device=device
                )

        # Generate molecule information and MO embeddings
        atom_type_embedding_per_atom, irrep_string_per_atom = hf_utils.mos_to_irrep_strings(
            mol
        )
        mo_embeddings_padded, _, _, _ = hf_utils.embed_mos_on_atoms(
            mo_coeff,
            max_n_per_l,
            irrep_string_per_atom,
            atom_type_embedding_per_atom,
        )

        mo_embeddings_orthog_padded = None
        if compute_orthogonal:
            mo_embeddings_orthog_padded, _, _, _ = hf_utils.embed_mos_on_atoms(
                mo_orthog,
                max_n_per_l,
                irrep_string_per_atom,
                atom_type_embedding_per_atom,
            )

        mo_embeddings_loc_padded = None
        mo_embeddings_loc_orthog_padded = None
        if compute_localized:
            mo_embeddings_loc_padded, _, _, _ = hf_utils.embed_mos_on_atoms(
                mo_coeff_loc,
                max_n_per_l,
                irrep_string_per_atom,
                atom_type_embedding_per_atom,
            )
            if compute_orthogonal:
                mo_embeddings_loc_orthog_padded, _, _, _ = hf_utils.embed_mos_on_atoms(
                    mo_loc_orthog,
                    max_n_per_l,
                    irrep_string_per_atom,
                    atom_type_embedding_per_atom,
                )

        # Frozen-core energies (only if integrals present)
        e_corr_mp2_fc = None
        e_corr_ccsd_fc = None
        if compute_integral and integral_2p_canonical is not None:
            e_corr_mp2_fc, e_corr_ccsd_fc = cc_utils.calculate_fc_energies(
                t2_mp2,
                t1_ccsd,
                t2_ccsd,
                integral_2p_canonical,
                n_core_electrons_t,
            )

        return cls(
            atom_type=atom_type,
            n_core_electrons=n_core_electrons_t,
            atom_positions=atom_positions,
            mo_energies=mo_energies,
            e_corr_mp2=e_corr_mp2,
            e_corr_ccsd=e_corr_ccsd,
            t1_ccsd_canonical=t1_ccsd,
            t1_ccsd_localized=t1_ccsd_loc,
            t2_ccsd_canonical=t2_ccsd,
            t2_ccsd_localized=t2_ccsd_loc,
            t2_mp2_canonical=t2_mp2,
            t2_mp2_localized=t2_mp2_loc,
            mo_embeddings_canonical_original=mo_embeddings_padded,
            mo_embeddings_canonical_orthogonal=mo_embeddings_orthog_padded,
            mo_embeddings_localized_original=mo_embeddings_loc_padded,
            mo_embeddings_localized_orthogonal=mo_embeddings_loc_orthog_padded,
            integral_2p_canonical=integral_2p_canonical,
            integral_2p_localized=integral_2p_localized,
            e_corr_mp2_fc=e_corr_mp2_fc,
            e_corr_ccsd_fc=e_corr_ccsd_fc,
        )

    def to_payloads(self) -> Dict[str, Dict[str, Any]]:
        """Return the three payload dicts that get serialized to disk."""
        payloads: Dict[str, Dict[str, Any]] = {}
        for group_name, names in self.DATA_TO_SAVE.items():
            payloads[group_name] = {
                data_name: getattr(self, data_name)
                if hasattr(self, data_name)
                else None
                for data_name in names
            }
        return payloads

    def save_to_dir(self, data_dir: str):
        os.makedirs(data_dir, exist_ok=True)
        payloads = self.to_payloads()
        torch.save(payloads["canonical"], os.path.join(data_dir, "canonical.pt"))
        torch.save(payloads["localized"], os.path.join(data_dir, "localized.pt"))
        torch.save(
            payloads["molecule_data"],
            os.path.join(data_dir, "molecule_data.pt"),
        )

# Online stats aggregator using Chan/Welford combination rules
class OnlineStats:
    def __init__(self, dtype=torch.float32):
        self.count = 0
        self.mean = None
        self.M2 = None
        self.max = None
        self.min = None
        self.lap_vals = []  # store per-file medians for robust Laplacian variance approximation
        self.dtype = dtype

    def update_from_tensor(self, t: torch.Tensor):
        # Flatten to treat all elements uniformly
        t_flat = t.reshape(-1)
        if t_flat.numel() == 0:
            return
        n = int(t_flat.numel())
        t_mean = t_flat.mean()
        # Unbiased=False to get population variance; M2 = var * n
        t_var = t_flat.var(unbiased=False)
        t_M2 = t_var * n
        t_max = t_flat.max()
        t_min = t_flat.min()
        # Per-file robust dispersion proxy
        lap_med = torch.abs(t_flat - t_mean).median()
        self.combine(n, t_mean, t_M2, t_max, t_min, lap_med)

    def combine(self, n: int, mean: torch.Tensor, M2: torch.Tensor, max_v: torch.Tensor, min_v: torch.Tensor, lap_med: torch.Tensor):
        if self.count == 0:
            self.count = n
            self.mean = mean.to(dtype=self.dtype)
            self.M2 = M2.to(dtype=self.dtype)
            self.max = max_v.to(dtype=self.dtype)
            self.min = min_v.to(dtype=self.dtype)
        else:
            n1 = self.count
            n2 = n
            delta = (mean.to(dtype=self.dtype) - self.mean)
            tot = n1 + n2
            self.mean = self.mean + delta * (n2 / tot)
            self.M2 = self.M2 + M2.to(dtype=self.dtype) + delta * delta * (n1 * n2 / tot)
            self.count = tot
            self.max = torch.maximum(self.max, max_v.to(dtype=self.dtype))
            self.min = torch.minimum(self.min, min_v.to(dtype=self.dtype))
        # store scalar per-file laplacian dispersion value
        self.lap_vals.append(lap_med.detach().to(dtype=self.dtype))

    def finalize(self):
        if self.count == 0:
            return None
        mean = self.mean
        var = self.M2 / self.count
        max_min = 0.5 * (self.max - self.min)
        lap_div = torch.log(torch.tensor(2.0, dtype=self.dtype))
        lap_var = torch.median(torch.stack(self.lap_vals)) / lap_div
        return (mean, var, max_min, lap_var)

    def state_dict(self) -> dict:
        if self.count == 0:
            return {
                "version": 1,
                "dtype": _dtype_to_name(self.dtype),
                "count": 0,
                "mean": None,
                "M2": None,
                "max": None,
                "min": None,
                "lap_vals": None,
            }

        lap_vals = None
        if self.lap_vals:
            lap_vals = torch.stack([v.detach().cpu() for v in self.lap_vals])

        return {
            "version": 1,
            "dtype": _dtype_to_name(self.dtype),
            "count": int(self.count),
            "mean": self.mean.detach().cpu(),
            "M2": self.M2.detach().cpu(),
            "max": self.max.detach().cpu(),
            "min": self.min.detach().cpu(),
            "lap_vals": lap_vals,
        }

    @classmethod
    def from_state_dict(cls, state: dict, *, dtype: Optional[torch.dtype] = None) -> "OnlineStats":
        resolved_dtype = dtype if dtype is not None else _dtype_from_name(state.get("dtype", "float32"))
        obj = cls(dtype=resolved_dtype)

        obj.count = int(state.get("count", 0))
        if obj.count == 0:
            obj.mean = None
            obj.M2 = None
            obj.max = None
            obj.min = None
            obj.lap_vals = []
            return obj

        def _to_dtype(x):
            if x is None:
                return None
            return torch.as_tensor(x, dtype=resolved_dtype)

        obj.mean = _to_dtype(state.get("mean"))
        obj.M2 = _to_dtype(state.get("M2"))
        obj.max = _to_dtype(state.get("max"))
        obj.min = _to_dtype(state.get("min"))

        lap_vals = state.get("lap_vals")
        if lap_vals is None:
            obj.lap_vals = []
        else:
            lap_vals_t = torch.as_tensor(lap_vals, dtype=resolved_dtype)
            obj.lap_vals = [v for v in lap_vals_t.reshape(-1)]

        return obj

    def merge_inplace(self, other: "OnlineStats"):
        if other is None or other.count == 0:
            return self
        if self.count == 0:
            loaded = OnlineStats.from_state_dict(other.state_dict(), dtype=self.dtype)
            self.count = loaded.count
            self.mean = loaded.mean
            self.M2 = loaded.M2
            self.max = loaded.max
            self.min = loaded.min
            self.lap_vals = list(loaded.lap_vals)
            return self

        n1 = int(self.count)
        n2 = int(other.count)
        tot = n1 + n2

        other_mean = other.mean.to(dtype=self.dtype)
        other_M2 = other.M2.to(dtype=self.dtype)
        other_max = other.max.to(dtype=self.dtype)
        other_min = other.min.to(dtype=self.dtype)
        delta = other_mean - self.mean

        self.mean = self.mean + delta * (n2 / tot)
        self.M2 = self.M2 + other_M2 + delta * delta * (n1 * n2 / tot)
        self.count = tot
        self.max = torch.maximum(self.max, other_max)
        self.min = torch.minimum(self.min, other_min)
        if getattr(other, "lap_vals", None):
            self.lap_vals.extend([v.detach().to(dtype=self.dtype) for v in other.lap_vals])
        return self


class DataHolderOnlineStats:
    """Streaming dataset statistics accumulator.

    Owns a set of `OnlineStats` aggregators and provides:
      - `update(dh: DataHolder)` to stream in one sample
      - `finalize()` to compute final tuples (mean, var, max_min, lap_var)
      - `dump(dataset_path)` to write `{datasetpath}/stats.json` file

    Keys match the existing MODataset expectations.
    """

    def __init__(
        self,
        dtype: torch.dtype,
        compute_localized: bool = True,
    ):
        self.dtype = dtype
        self.compute_localized = bool(compute_localized)
        self.eps = _safe_dtype_eps(dtype)

        self._aggs = {
            "t1_ccsd_canonical": OnlineStats(dtype=dtype),
            "t2_ccsd_canonical": OnlineStats(dtype=dtype),
            "t2_ccsd_canonical_log": OnlineStats(dtype=dtype),
            "t2_diff_canonical": OnlineStats(dtype=dtype),
            "t2_diff_canonical_log": OnlineStats(dtype=dtype),
        }

        if self.compute_localized:
            self._aggs.update(
                {
                    "t1_ccsd_localized": OnlineStats(dtype=dtype),
                    "t2_ccsd_localized": OnlineStats(dtype=dtype),
                    "t2_ccsd_localized_log": OnlineStats(dtype=dtype),
                    "t2_diff_localized": OnlineStats(dtype=dtype),
                    "t2_diff_localized_log": OnlineStats(dtype=dtype),
                }
            )

    def update(self, dh: "DataHolder"):
        if dh is None:
            return

        # Canonical
        t1_can = dh.t1_ccsd_canonical
        t2_can = dh.t2_ccsd_canonical
        t2_mp2_can = dh.t2_mp2_canonical
        t2_diff_can = t2_can - t2_mp2_can

        self._aggs["t1_ccsd_canonical"].update_from_tensor(t1_can)
        self._aggs["t2_ccsd_canonical"].update_from_tensor(t2_can)
        self._aggs["t2_diff_canonical"].update_from_tensor(t2_diff_can)
        self._aggs["t2_ccsd_canonical_log"].update_from_tensor(
            torch.log(torch.clamp(torch.abs(t2_can), min=self.eps))
        )
        self._aggs["t2_diff_canonical_log"].update_from_tensor(
            torch.log(torch.clamp(torch.abs(t2_diff_can), min=self.eps))
        )

        if not self.compute_localized:
            return

        # Localized
        t1_loc = dh.t1_ccsd_localized
        t2_loc = dh.t2_ccsd_localized
        t2_mp2_loc = dh.t2_mp2_localized
        t2_diff_loc = t2_loc - t2_mp2_loc

        self._aggs["t1_ccsd_localized"].update_from_tensor(t1_loc)
        self._aggs["t2_ccsd_localized"].update_from_tensor(t2_loc)
        self._aggs["t2_diff_localized"].update_from_tensor(t2_diff_loc)
        self._aggs["t2_ccsd_localized_log"].update_from_tensor(
            torch.log(torch.clamp(torch.abs(t2_loc), min=self.eps))
        )
        self._aggs["t2_diff_localized_log"].update_from_tensor(
            torch.log(torch.clamp(torch.abs(t2_diff_loc), min=self.eps))
        )

    def finalize(self) -> dict:
        stats_to_save = {}
        for key, agg in self._aggs.items():
            finalized = agg.finalize()
            if finalized is not None:
                stats_to_save[key] = finalized
        return stats_to_save

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "dtype": _dtype_to_name(self.dtype),
            "compute_localized": bool(self.compute_localized),
            "aggs": {k: v.state_dict() for k, v in self._aggs.items()},
        }

    @classmethod
    def from_state_dict(cls, state: dict, *, dtype: Optional[torch.dtype] = None) -> "DataHolderOnlineStats":
        resolved_dtype = dtype if dtype is not None else _dtype_from_name(state.get("dtype", "float32"))
        meta = state.get("meta", {})
        obj = cls(
            dtype=resolved_dtype,
            compute_localized=bool(state.get("compute_localized", True)),
        )

        obj._aggs = {}
        for k, agg_state in state.get("aggs", {}).items():
            obj._aggs[k] = OnlineStats.from_state_dict(agg_state, dtype=resolved_dtype)
        return obj

    def save(self, file_path: str):
        """Serialize the *accumulator state* (not finalized stats) to disk."""
        torch.save(self.state_dict(), file_path)

    @classmethod
    def load(cls, file_path: str, *, dtype: Optional[torch.dtype] = None) -> "DataHolderOnlineStats":
        try:
            state = torch.load(file_path, map_location="cpu", weights_only=True)
        except TypeError:
            # Older torch versions don't support weights_only
            state = torch.load(file_path, map_location="cpu")
        return cls.from_state_dict(state, dtype=dtype)

    def merge_inplace(self, other: "DataHolderOnlineStats"):
        if other is None:
            return self

        # Union keys, merge stats
        for key, other_agg in getattr(other, "_aggs", {}).items():
            if key not in self._aggs:
                self._aggs[key] = OnlineStats(dtype=self.dtype)
            self._aggs[key].merge_inplace(other_agg)

        self.compute_localized = bool(self.compute_localized or getattr(other, "compute_localized", False))
        return self

    def dump(self, dataset_path: str, verbose: bool = True) -> dict:
        os.makedirs(dataset_path, exist_ok=True)
        stats_to_save = self.finalize()

        if not stats_to_save:
            if verbose:
                print(
                    "Warning: no statistics computed; skipping statistics saving.",
                    flush=True,
                )
            return {}


        json_path = os.path.join(dataset_path, "stats.json")
        stats_to_save_jsonable = {k: to_jsonable(v) for k, v in stats_to_save.items()}
        with open(json_path, "w") as f:
            json.dump(stats_to_save_jsonable, f, indent=4)

        for key, values in stats_to_save.items():
            if verbose:
                mean, var, max_min, lap_var = values
                print(
                    f"{key} - mean: {mean}, var: {var}, max_min: {max_min}, lap_var: {lap_var}",
                    flush=True,
                )
        return stats_to_save


def normalize_embeddings(mo_embeddings):
    *leading_dims, n_atom, n_feature = mo_embeddings.shape
    x = einops.rearrange(
        mo_embeddings, "... n_atom n_feature -> ... (n_atom n_feature)"
    )
    norms = torch.norm(x, dim=-1, keepdim=True) + 1e-8
    x = x / norms
    x = einops.rearrange(
        x,
        "... (n_atom n_feature) -> ... n_atom n_feature",
        n_atom=n_atom,
        n_feature=n_feature,
    )
    return x


def smooth_distance_factor(pos, max_radius, max_neighbor):
    """
    Calculate the smooth distance factor matrix.

    Parameters:
    pos (torch.Tensor): Tensor of shape (n_atom, 3) representing the positions of the atoms.
    max_radius (float): The maximum radius within which to consider neighbors.
    max_neighbor (int): The maximum number of neighbors to consider.

    Returns:
    torch.Tensor: Tensor of shape (n_atom, n_atom) representing the smooth distance factors.
    """
    # Compute the radius graph with a maximum number of neighbors
    edge_index = radius_graph(
        pos, r=max_radius, max_num_neighbors=max_neighbor, loop=True
    )

    # Calculate pairwise distances for the edges
    row, col = edge_index
    distances = (pos[row] - pos[col]).norm(dim=1)

    # Apply the soft unit step function to the distances
    edge_weight = soft_unit_step(10 * (1 - distances / max_radius))

    # Create a sparse matrix for edge weights
    n_atom = pos.size(0)
    edge_weight_matrix = torch.sparse_coo_tensor(
        edge_index, edge_weight, (n_atom, n_atom)
    )

    # Convert the sparse matrix to a dense format
    edge_weight_dense = edge_weight_matrix.to_dense()

    return edge_weight_dense.float()


def one_hot_encode(elements, element_to_index, pad=0):
    num_unique_elements = len(element_to_index) + pad
    one_hot_matrix = torch.eye(num_unique_elements)
    indices = [element_to_index[element] for element in elements]
    return one_hot_matrix[indices]


def get_edge_vectors_and_lengths(
    positions: torch.Tensor,  # [n_nodes, 3]
    edge_index: torch.Tensor,  # [2, n_edges]
    # shifts: torch.Tensor,  # [n_edges, 3]
    normalize: bool = False,
    eps: float = 1e-9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sender = edge_index[0]
    receiver = edge_index[1]
    # vectors = positions[receiver] - positions[sender] + shifts  # [n_edges, 3]
    vectors = positions[receiver] - positions[sender]
    lengths = torch.linalg.norm(vectors, dim=-1, keepdim=True)  # [n_edges, 1]
    if normalize:
        vectors_normed = vectors / (lengths + eps)
        return vectors_normed, lengths

    return vectors, lengths


def get_atom_type(molecule_string):
    lines = molecule_string.strip().split("\n")
    atom_types = [line.split()[0] for line in lines]
    return atom_types



def save_to_h5_dataset(group, name, data):
    assert isinstance(data, np.ndarray)
    if name in group:
        # Append to existing dataset
        current_size = group[name].shape[0]
        new_size = current_size + len(data)
        group[name].resize(new_size, axis=0)
        group[name][current_size:] = data
        print(f"Appended to existing dataset: {name}")
    else:
        # Create new dataset
        group.create_dataset(
            name,
            data=data,
            maxshape=(None,) + data.shape[1:],
            chunks=True,
            compression="gzip",
        )
        print(f"Created new dataset: {name}")

def get_geo_data(
    atom_position: torch.Tensor,
    atom_type: torch.Tensor,
    element_to_index: dict,
    n_mo: int,
    max_radius: float,
    max_n_neighbors: int,
):
    n_atom = int(atom_position.shape[0])
    smooth_distance = smooth_distance_factor(atom_position, max_radius, max_n_neighbors)
    atom_type_str = [Z_TO_SYMBOL[i] for i in atom_type.tolist()]
    one_hot_encoded = one_hot_encode(atom_type_str, element_to_index)

    edge_src, edge_dst = radius_graph(
        atom_position, max_radius, max_num_neighbors=max_n_neighbors
    )
    vector, length = get_edge_vectors_and_lengths(
        positions=atom_position, edge_index=torch.stack([edge_src, edge_dst], dim=0)
    )

    edge_src_broadcast = torch.cat([edge_src + i * n_atom for i in range(n_mo)])
    edge_dst_broadcast = torch.cat([edge_dst + i * n_atom for i in range(n_mo)])
    edge_index_broadcast = torch.stack([edge_src_broadcast, edge_dst_broadcast], dim=0)
    pos_broadcast = einops.repeat(
        atom_position, "n_atoms d -> (n_mos n_atoms) d", n_mos=n_mo
    )
    length_broadcast = einops.repeat(
        length, "n_edges 1 -> (n_mos n_edges) 1", n_mos=n_mo
    )
    vector_broadcast = einops.repeat(
        vector, "n_edges f -> (n_mos n_edges) f", n_mos=n_mo
    )
    one_hot_encoded_broadcast = einops.repeat(
        one_hot_encoded, "n_atoms d -> (n_mos n_atoms) d", n_mos=n_mo
    )

    geo_data = Data(pos=pos_broadcast, edge_index=edge_index_broadcast)
    geo_data.length, geo_data.vector, geo_data.one_hot = (
        length_broadcast,
        vector_broadcast,
        one_hot_encoded_broadcast,
    )
    geo_data.z = geo_data.one_hot

    # Handle looped edges
    edge_src_loop, edge_dst_loop = radius_graph(
        atom_position, max_radius, max_num_neighbors=max_n_neighbors, loop=True
    )
    vector_loop, length_loop = get_edge_vectors_and_lengths(
        positions=atom_position,
        edge_index=torch.stack([edge_src_loop, edge_dst_loop], dim=0),
    )

    edge_src_loop_broadcast = torch.cat(
        [edge_src_loop + i * n_atom for i in range(n_mo)]
    )
    edge_dst_loop_broadcast = torch.cat(
        [edge_dst_loop + i * n_atom for i in range(n_mo)]
    )
    edge_index_loop_broadcast = torch.stack(
        [edge_src_loop_broadcast, edge_dst_loop_broadcast], dim=0
    )
    length_loop_broadcast = einops.repeat(
        length_loop, "n_edges 1 -> (n_mos n_edges) 1", n_mos=n_mo
    )
    vector_loop_broadcast = einops.repeat(
        vector_loop, "n_edges f -> (n_mos n_edges) f", n_mos=n_mo
    )
    geo_data.edge_index_loop, geo_data.length_loop, geo_data.vector_loop = (
        edge_index_loop_broadcast,
        length_loop_broadcast,
        vector_loop_broadcast,
    )

    # mo_embeddings = einops.rearrange(mo_embeddings, 'n_mos n_atoms n_hidden -> (n_mos n_atoms) n_hidden')
    # geo_data.mo_embeddings = mo_embeddings

    return geo_data, smooth_distance


# -- XYZ file handling --

def load_xyz_from_xyz_traj(path: str) -> List[Molecule]:
    """Load an XYZ trajectory file into frames: list[molecule], molecule=list[(sym, [x,y,z])]."""
    molecules: List[Molecule] = []
    with open(path) as f:
        while True:
            header = f.readline()
            if not header:
                break  # EOF
            header = header.strip()
            if not header:
                continue  # skip stray blank lines

            try:
                num_atoms = int(header.split()[0])
            except ValueError:
                raise ValueError(
                    f"Invalid XYZ header line, expected atom count, got: {header!r}"
                )

            # comment line (may be empty), consume it even if blank/missing
            _ = f.readline()

            mol: Molecule = []
            for _ in range(num_atoms):
                line = f.readline()
                if not line:
                    raise ValueError("Unexpected EOF while reading atom lines")
                parts = line.strip().split()
                if len(parts) < 4:
                    raise ValueError(f"Invalid atom line (need symbol x y z): {line!r}")
                sym = parts[0]
                x, y, z = map(float, parts[1:4])
                mol.append((sym, [x, y, z]))

            molecules.append(mol)
    return molecules

