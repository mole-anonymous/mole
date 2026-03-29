"""
Smoke test for the trainer (with fake data and model).
"""

import math
from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

from egsmole.trainer.trainer import Trainer as EgTrainer


@pytest.mark.parametrize("readout_type", ["t2_diff", "t2_ccsd"])
def test_training_smoke_cpu(tmp_path, readout_type):
    """Trainer-only smoke test.

    Ensures the LightningModule wiring in egsmole.trainer.Trainer works end-to-end
    without relying on MODataset or PySCF.
    """

    base_trainer_cfg_path = (
        Path(__file__).resolve().parents[1] / "configs" / "trainer" / "default.yaml"
    )
    base_trainer_cfg = OmegaConf.load(base_trainer_cfg_path)
    trainer_cfg = OmegaConf.merge(
        base_trainer_cfg,
        {
            "seed": 0,
            "grad_norm_window": 4,
            "grad_norm_clipping_factor": None,
            "readout_type": readout_type,
            "t1_loss_factor": 1.0,
            "loss_function": "l1_loss",
            "base_lr": 1e-3,
            "weight_decay": 0.0,
            "optimizer": "Adam",
            "scheduler": {"type": "StepLR", "params": {"step_size": 1, "gamma": 0.9}},
            "batch_size": 2,
            "shuffle": False,
            "split_ratios": [0.5, 0.25],
            "stratified": False,
            "mols": None,
            "num_workers": 0,
            "pin_memory": False,
            "prefetch_factor": None,
            "persistent_workers": False,
            "process_data_on_device": False,
            "wandb": {
                "project_name": "TEST",
                "wandb_mode": "offline",
                "log_images": False,
                "log_parameters": False,
                "log_gradients": False,
                "wandb_run_name": None,
            },
            "overfit": {"overfit_mode": False},
            "save_splits": False,
        },
    )

    cfg = OmegaConf.create(
        {
            "trainer": trainer_cfg,
            "dataset": {
                "_target_": "tests.testing_dummies.DummyCCSDDataset",
                "length": 4,
                "n_oc": 2,
                "n_vi": 2,
                "seed": 0,
                "dtype": "float32",
            },
            "model": {
                "_target_": "tests.testing_dummies.DummyT1T2Model",
                "_partial_": True,
                "transformer_block_cfg": {"avg_num_neighbors": 5},
                "t2_readout_cfg": {"max_n_oc": None},
            },
        }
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

    # Ensure the metric used for scheduler monitoring was produced.
    metric = pl_trainer.callback_metrics.get("val_model_energy_percentage_error")
    assert metric is not None
    assert torch.isfinite(metric)
    assert not math.isnan(float(metric))
