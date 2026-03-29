"""
Smoke test for training loop with MODataset.
Uses fake data, but the actual model and trainer.
"""

import math
from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
import e3nn
from omegaconf import OmegaConf

from egsmole.utils.data_utils import (
    DataHolder,
    DataHolderOnlineStats,
)
from egsmole.utils.cc_utils import calculate_ccsd_energy
from egsmole.trainer.trainer import Trainer as EgTrainer
from egsmole.utils.hf_utils import get_max_n_per_l_for_basis, int_to_p
import json


def _infer_mo_embedding_feature_dim(*, basis_set: str, up_to_element: str) -> int:
    max_n_per_l = get_max_n_per_l_for_basis(basis_set, up_to_element=up_to_element)
    irreps_input = e3nn.o3.Irreps(
        (
            "".join(
                [
                    f"{m}x{l}{int_to_p[(-1) ** l]}+"
                    for l, m in enumerate(max_n_per_l.values())
                ]
            )
        )[:-1]
    ).simplify()
    return int(irreps_input.dim)


def _build_tiny_modataset_on_disk(
    tmp_path: Path,
    *,
    n_samples: int = 4,
    basis_set: str = "def2-svp",
    up_to_element: str = "S",
) -> str:
    """Create a minimal on-disk dataset layout that MODataset can read.

    This avoids PySCF by fabricating a few consistent DataHolder samples.
    """

    dataset_path = tmp_path / "tiny_modataset"
    dataset_path.mkdir(parents=True, exist_ok=True)

    # Keep everything fixed-size so MODataset.custom_collate_fn can stack.
    n_oc, n_vi = 2, 2
    n_mo = n_oc + n_vi
    n_atom = 2
    n_feat = _infer_mo_embedding_feature_dim(
        basis_set=basis_set, up_to_element=up_to_element
    )

    gen = torch.Generator().manual_seed(0)
    stats = DataHolderOnlineStats(dtype=torch.float32, compute_localized=True)

    for i in range(n_samples):
        atom_positions = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32
        )
        atom_type = torch.tensor([1, 1], dtype=torch.int64)

        t1 = torch.randn(n_oc, n_vi, generator=gen, dtype=torch.float32)
        t2 = torch.randn(n_oc, n_oc, n_vi, n_vi, generator=gen, dtype=torch.float32)
        t2_mp2 = torch.randn(n_oc, n_oc, n_vi, n_vi, generator=gen, dtype=torch.float32)

        # MODataset/energy code expects integral_2p in (oc, vi, oc, vi).
        integral_2p = torch.randn(
            n_oc, n_vi, n_oc, n_vi, generator=gen, dtype=torch.float32
        )

        e_ccsd = calculate_ccsd_energy(t1, t2, integral_2p) + torch.tensor(
            1.0, dtype=torch.float64
        )
        e_mp2 = calculate_ccsd_energy(t1, t2_mp2, integral_2p) + torch.tensor(
            1.0, dtype=torch.float64
        )

        mo_embeddings = torch.randn(
            n_mo, n_atom, n_feat, generator=gen, dtype=torch.float32
        )
        mo_energies = torch.randn(n_mo, generator=gen, dtype=torch.float32)

        dh = DataHolder(
            atom_type=atom_type,
            n_core_electrons=0,
            atom_positions=atom_positions,
            mo_energies=mo_energies,
            e_corr_mp2=e_mp2.to(torch.float32),
            e_corr_mp2_fc=e_mp2.to(torch.float32),
            e_corr_ccsd=e_ccsd.to(torch.float32),
            e_corr_ccsd_fc=e_ccsd.to(torch.float32),
            t1_ccsd_canonical=t1,
            t1_ccsd_localized=t1,
            t2_ccsd_canonical=t2,
            t2_ccsd_localized=t2,
            t2_mp2_canonical=t2_mp2,
            t2_mp2_localized=t2_mp2,
            integral_2p_canonical=integral_2p,
            integral_2p_localized=integral_2p,
            mo_embeddings_canonical_original=mo_embeddings,
            mo_embeddings_canonical_orthogonal=mo_embeddings,
            mo_embeddings_localized_original=mo_embeddings,
            mo_embeddings_localized_orthogonal=mo_embeddings,
        )

        sample_dir = dataset_path / f"data_{i}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        dh.save_to_dir(str(sample_dir))
        stats.update(dh)

    # MODataset expects these at dataset root
    stats.dump(str(dataset_path), verbose=False)

    meta = {
        "max_n_oc": n_oc,
        "max_n_vi": n_vi,
        "max_n_atom": n_atom,
        "min_n_ce": 0,
        "max_element": up_to_element,
    }
    (dataset_path / "meta.json").write_text(json.dumps(meta, indent=2))
    return str(dataset_path)


def test_training_smoke_cpu_modataset(tmp_path):
    readout_type = "t2_diff"
    basis_set = "def2-svp"
    up_to_element = "S"
    dataset_path = _build_tiny_modataset_on_disk(
        Path(tmp_path), n_samples=2, basis_set=basis_set, up_to_element=up_to_element
    )

    base_trainer_cfg_path = (
        Path(__file__).resolve().parents[1] / "configs" / "trainer" / "default.yaml"
    )
    base_trainer_cfg = OmegaConf.load(base_trainer_cfg_path)
    trainer_cfg = OmegaConf.merge(
        base_trainer_cfg,
        {
            "seed": 0,
            "readout_type": readout_type,
            "base_lr": 1e-3,
            "scheduler": {"type": "StepLR", "params": {"step_size": 1, "gamma": 0.9}},
            "shuffle": False,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "wandb": {
                "project_name": "TEST",
                "wandb_mode": "offline",
                "log_images": False,
                "log_parameters": False,
                "log_gradients": False,
                "wandb_run_name": None,
            },
        },
    )

    dataset_cfg = {
        "_target_": "egsmole.dataset.MODataset.MODataset",
        "basis_set": basis_set,
        "dataset_path": dataset_path,
        "mo_type": "localized_original",
        "dtype": "float32",
        "compute_integral": True,
        "compute_localized": True,
        "compute_orthogonal": True,
        "use_frozen_cores": True,
        "max_radius": 4,
        "max_n_neighbors": 32,
        "max_n_oc": 2,
    }

    base_model_cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "model"
        / "fully_sign_equivariant_tiny.yaml"
    )
    base_model_cfg = OmegaConf.load(base_model_cfg_path)
    model_cfg = OmegaConf.merge(
        base_model_cfg,
        {
            "basis_set": basis_set,
            "up_to_element": up_to_element,
            "t2_readout_cfg": {
                "pair_to_quadruple_feature_module_cfg": {"use_chunk": False},
            },
        },
    )

    cfg = OmegaConf.create(
        {"trainer": trainer_cfg, "dataset": dataset_cfg, "model": model_cfg}
    )

    model = EgTrainer(cfg)
    model.initialize_datasets()
    model.setup_model()

    pl_trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        log_every_n_steps=1,
        deterministic=True,
    )

    pl_trainer.fit(model)

    metric = pl_trainer.callback_metrics.get("val_model_energy_percentage_error")
    assert metric is not None
    assert torch.isfinite(metric)
    assert not math.isnan(float(metric))
