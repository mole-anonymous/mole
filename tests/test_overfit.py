"""Single-molecule PySCF integration overfit test.

This test generates a tiny on-disk MODataset from one molecule computed via
PySCF (HF/MP2/CCSD blocks), then runs the Lightning trainer with
`overfit_batches=1` to ensure the model can fit that single example to very low
error (< 1e-3 Ha on `val_model_energy_error`).

It is intentionally gated because it requires PySCF (and a GPU for training): set
`RUN_OVERFIT=1` to enable.
"""

import math
import os
from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import EarlyStopping

from egsmole.trainer.trainer import Trainer as EgTrainer  # noqa: E402
from egsmole.dataset.MODataprep import MODataprep  # noqa: E402

_RUN_OVERFIT = os.environ.get("RUN_OVERFIT", "0") in {"1", "true", "True"}


def _setup_single_sample_modataset(tmp_path: Path) -> str:
    dataset_path = tmp_path / "tiny_modataset_pyscf"
    preprocessed = dataset_path / "preprocessed"
    processed_data = preprocessed / "processed_data"
    processed_data.mkdir(parents=True, exist_ok=True)

    # Small molecule + basis to keep HF/MP2/CCSD quick, but large enough that
    # localization is well-behaved.
    xyz = """
    3

    O  0.000000  0.000000  0.000000
    H  0.758602  0.000000  0.504284
    H -0.758602  0.000000  0.504284
    """

    #TODO: refactor to parametrize by molecule and basis
    # xyz = """
    # 8
    
    # C     -0.755534    0.016504    0.021793
    # C      0.955404   -0.020871   -0.027559
    # H     -1.142993   -0.844097    0.575198
    # H     -1.106038    0.928669    0.513854
    # H     -1.169933   -0.009884   -0.990430
    # H      1.305906   -0.933035   -0.519623
    # H      1.342863    0.839735   -0.580961
    # H      1.369803    0.005515    0.984666
    # """

    xyz_path = dataset_path / "input.xyz"
    with open(xyz_path, "w") as f:
        f.write(xyz)

    dataprep = MODataprep(
        basis_set="def2-svp",
        data_type="ccsd",
        dataset_path=str(dataset_path),
        xyz_path=str(xyz_path),
        dtype="float32",
        compute_localized=True,
        compute_orthogonal=True,
        compute_integral=True,
        up_to_element="S",
    )

    dataprep.run()

    return str(dataset_path)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("readout_type", ["t2_diff"])
@pytest.mark.parametrize("model_cfg_yaml", ["fully_sign_equivariant_tiny.yaml", "fully_sign_equivariant_tiny_cueq.yaml"])
@pytest.mark.skipif(
    not _RUN_OVERFIT,
    reason="Set RUN_OVERFIT=1 to enable the single-molecule PySCF overfit integration test.",
)
def test_overfit_pyscf_modataset(tmp_path, readout_type, model_cfg_yaml):
    dataset_path = _setup_single_sample_modataset(Path(tmp_path))

    base_trainer_cfg_path = (
        Path(__file__).resolve().parents[1] / "configs" / "trainer" / "default.yaml"
    )
    base_trainer_cfg = OmegaConf.load(base_trainer_cfg_path)
    trainer_cfg = OmegaConf.merge(
        base_trainer_cfg,
        {
            "seed": 0,
            "readout_type": readout_type,
            "weight_decay": 1e-4,
            "scheduler": {"type": "StepLR", "params": {"step_size": 80, "gamma": 0.95}},
            "wandb": {
                "project_name": "TEST",
                "wandb_mode": "offline",
                "log_images": False,
                "log_parameters": False,
                "log_gradients": False,
                "wandb_run_name": None,
            },
            "num_workers": 0,
            "pin_memory": False,
            "prefetch_factor": None,
            "persistent_workers": True,
            "process_data_on_device": True,
        },
    )

    dataset_cfg = {
        "_target_": "egsmole.dataset.MODataset.MODataset",
        "basis_set": "def2-svp",
        "dataset_path": dataset_path,
        "mo_type": "localized_orthogonal",
        "dtype": "float32",
        "compute_integral": True,
        "compute_localized": True,
        "compute_orthogonal": True,
        "use_frozen_cores": True,
        "max_radius": 4,
        "max_n_neighbors": 32,
    }

    base_model_cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "model"
        / model_cfg_yaml
    )
    base_model_cfg = OmegaConf.load(base_model_cfg_path)

    model_cfg = OmegaConf.merge(
        base_model_cfg,
        {
            "basis_set": "def2-svp",
            "up_to_element": "S",
            "t2_readout_cfg": {
                "pair_to_quadruple_feature_module_cfg": {
                    "use_chunk": False,
                },
            },
        },
    )

    cfg = OmegaConf.create(
        {
            "trainer": trainer_cfg,
            "dataset": dataset_cfg,
            "model": model_cfg,
        }
    )

    model = EgTrainer(cfg)
    model.initialize_datasets()
    model.setup_model()

    max_overfit_epochs = 1000
    early_stop = EarlyStopping(
        monitor="train_model_energy_error_epoch",
        mode="min",
        stopping_threshold=1e-4,
        min_delta=0.0,
        patience=max_overfit_epochs,
        check_on_train_epoch_end=True,
    )

    pl_trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        accelerator="gpu",
        devices=1,
        logger=False,
        max_epochs=max_overfit_epochs,
        deterministic=True,
        # val_check_interval=100,
        check_val_every_n_epoch=max_overfit_epochs,
        overfit_batches=1,
        callbacks=[early_stop],
    )

    pl_trainer.fit(model)
    metric = pl_trainer.callback_metrics.get("train_model_energy_error_epoch")
    # print it
    print(f"train_model_energy_error: {metric}")
    assert metric is not None
    assert torch.isfinite(metric)
    assert not math.isnan(float(metric))
    assert abs(float(metric)) < 1e-3  # less than 1 mHa

    target_metric = pl_trainer.callback_metrics.get("train_target_energy_error_epoch")
    print(f"target_energy_error: {target_metric}")
    assert target_metric is not None
    assert torch.isfinite(target_metric)
    assert not math.isnan(float(target_metric))
    assert abs(float(target_metric)) < 1e-6  # less than 1 uHa
