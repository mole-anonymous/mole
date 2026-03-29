from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset

from egsmole.utils.cc_utils import calculate_ccsd_energy


class DummyT1T2Model(torch.nn.Module):
    """Minimal model that matches the Trainer contract: forward(batch) -> (t1, t2)."""

    def __init__(self, avg_num_neighbors: float | None = None, **_: object):
        super().__init__()
        self.avg_num_neighbors = avg_num_neighbors
        self.w_t1 = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        self.w_t2 = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(self, batch: Dict[str, torch.Tensor]):
        t1 = batch["t1_ccsd_norm1"].to(torch.float32)

        # Support both training modes.
        if "t2_diff_norm1" in batch:
            t2_in = batch["t2_diff_norm1"].to(torch.float32)
        else:
            t2_in = batch["t2_ccsd_norm1"].to(torch.float32)

        # Simple affine-ish mapping to ensure gradients exist.
        out_t1 = t1 * self.w_t1
        out_t2 = t2_in * self.w_t2
        return out_t1, out_t2


@dataclass
class DummySample:
    t1_ccsd: torch.Tensor  # [oc, vi]
    t2_ccsd: torch.Tensor  # [oc, oc, vi, vi]
    t2_mp2: torch.Tensor  # [oc, oc, vi, vi]
    integral_2p: torch.Tensor  # [oc, vi, oc, vi]
    e_corr_ccsd: torch.Tensor  # []
    e_corr_mp2: torch.Tensor  # []
    t1_shape: torch.Tensor  # [2]
    t2_shape: torch.Tensor  # [4]


class DummyCCSDDataset(Dataset):
    """A tiny dataset with the fields required by egsmole.trainer.Trainer.

    It is intentionally small and deterministic to make training-loop smoke tests fast.
    """

    def __init__(
        self,
        length: int = 4,
        n_oc: int = 2,
        n_vi: int = 2,
        seed: int = 0,
        dtype: str = "float32",
    ):
        super().__init__()
        self.length = int(length)
        self.n_oc = int(n_oc)
        self.n_vi = int(n_vi)
        self.seed = int(seed)

        self.dtype = dtype
        self._torch_dtype = torch.float64 if dtype == "float64" else torch.float32

        # Trainer.setup_model expects these.
        self.max_n_oc = self.n_oc
        self.min_n_ce = 0

        # Trainer.initialize_datasets reads these stats dynamically by key.
        # Keep scales non-zero.
        self.t1_ccsd_mean = torch.tensor(0.0, dtype=self._torch_dtype)
        self.t1_ccsd_scale = torch.tensor(1.0, dtype=self._torch_dtype)
        self.t2_ccsd_mean = torch.tensor(0.0, dtype=self._torch_dtype)
        self.t2_ccsd_scale = torch.tensor(1.0, dtype=self._torch_dtype)
        self.t2_diff_mean = torch.tensor(0.0, dtype=self._torch_dtype)
        self.t2_diff_scale = torch.tensor(1.0, dtype=self._torch_dtype)

        self._samples: List[DummySample] = []
        gen = torch.Generator().manual_seed(self.seed)

        for _ in range(self.length):
            t1 = torch.randn(
                self.n_oc, self.n_vi, generator=gen, dtype=self._torch_dtype
            )
            t2 = torch.randn(
                self.n_oc,
                self.n_oc,
                self.n_vi,
                self.n_vi,
                generator=gen,
                dtype=self._torch_dtype,
            )
            t2_mp2 = torch.randn(
                self.n_oc,
                self.n_oc,
                self.n_vi,
                self.n_vi,
                generator=gen,
                dtype=self._torch_dtype,
            )
            integral_2p = torch.randn(
                self.n_oc,
                self.n_vi,
                self.n_oc,
                self.n_vi,
                generator=gen,
                dtype=self._torch_dtype,
            )

            # Make energies non-zero and stable (avoid percentage division blowups).
            e_ccsd = calculate_ccsd_energy(t1, t2, integral_2p) + torch.tensor(
                1.0, dtype=torch.float64
            )
            e_mp2 = calculate_ccsd_energy(t1, t2_mp2, integral_2p) + torch.tensor(
                1.0, dtype=torch.float64
            )

            self._samples.append(
                DummySample(
                    t1_ccsd=t1,
                    t2_ccsd=t2,
                    t2_mp2=t2_mp2,
                    integral_2p=integral_2p,
                    e_corr_ccsd=e_ccsd.to(self._torch_dtype),
                    e_corr_mp2=e_mp2.to(self._torch_dtype),
                    t1_shape=torch.tensor([self.n_oc, self.n_vi], dtype=torch.int64),
                    t2_shape=torch.tensor(
                        [self.n_oc, self.n_oc, self.n_vi, self.n_vi], dtype=torch.int64
                    ),
                )
            )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self._samples[int(idx)]
        return {
            "t1_ccsd": s.t1_ccsd,
            "t2_ccsd": s.t2_ccsd,
            "t2_mp2": s.t2_mp2,
            "integral_2p": s.integral_2p,
            "e_corr_ccsd": s.e_corr_ccsd,
            "e_corr_mp2": s.e_corr_mp2,
            "t1_shape": s.t1_shape,
            "t2_shape": s.t2_shape,
        }

    def custom_collate_fn(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Stack tensors; keep everything as tensors to match Trainer expectations.
        batch: Dict[str, Any] = {}
        keys = items[0].keys()
        for k in keys:
            v0 = items[0][k]
            if torch.is_tensor(v0):
                batch[k] = torch.stack([it[k] for it in items], dim=0)
            else:
                batch[k] = [it[k] for it in items]
        return batch

    def compute_avg_n_neighbors(self, indices: List[int] | None = None) -> float:
        # Any deterministic positive float is fine for the smoke test.
        return float(self.n_oc * self.n_vi)
