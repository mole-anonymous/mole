import argparse
from pytorch_lightning import Trainer as PLTrainer
from egsmole.trainer.trainer import Trainer  # your LightningModule

import os
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from egsmole.utils.eval_utils import (
    cc_settings_default,
    cc_settings_chemical_accuracy, 
    cc_settings_intermediate,
    )
from egsmole.utils.eval_utils import (
    initialize_dataloader,
    cc_cycle_reduction_ml,
    ml_timing,
    cc_dipole,
    cc_rdm_diff,
    all_energy_evals,
)

from datetime import datetime
import json
import pandas as pd
from egsmole.utils.data_utils import to_jsonable
from pathlib import Path

def parser_helper():
    parser = argparse.ArgumentParser(description="Evaluate a model checkpoint on specified datasets.")
    parser.add_argument('--ckpt_path', type=str, required=True,
                  help='Path to the checkpoint directory.')
    parser.add_argument('--dataset_path', type=str, default="None",
                  help='''Dataset path (where the .pt files are). 
                    If left empty, uses the paths from the hydra config of the model.''')
    parser.add_argument('--prep_data', action='store_true', default=False,
                  help='Preprocess the data before evaluation.')
    default_dir_path = str(Path(__file__).resolve().parents[1] / "eval")
    parser.add_argument("--save_dir", type=str, default=default_dir_path, help="Directory to save evaluation results and logs")
    parser.add_argument('--extended_evals', action='store_true', default=False,
                  help='Run extended evaluations (cc_iter reduction, speedup, dipoles).')
    parser.add_argument('--energy_evals', action='store_true', default=False,
                  help='Run energy evaluations, RHF, UHF, CC, ML-CC, etc.')
    parser.add_argument('--max_samples', type=int, default=None,
                  help='Limit number of samples evaluated (head of dataset).')
    return parser

def main():
    args = parser_helper().parse_args()

    ckpt_path = args.ckpt_path
    # Safety checks for checkpoint path
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint path '{ckpt_path}' does not exist.")
    if not os.path.isfile(ckpt_path):
        raise ValueError(f"Checkpoint path '{ckpt_path}' is not a file.")

    try:
        model = Trainer.load_from_checkpoint(ckpt_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model from checkpoint: {e}")

    save_dir = args.save_dir

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    # Configure a CSV logger to write per-step test metrics to logs/my_exp_name/version_*/metrics.csv
    csv_logger = CSVLogger(save_dir=os.path.join(save_dir, "logs"),
                           name=f"test_{timestamp}")

    # # if you want to log results to wandB (no plots, just total metrics)
    # logger = WandbLogger(
    #     project="egsmole-eval",
    #     # config=OmegaConf.to_container(model.hparams, resolve=True, throw_on_missing=True),
    #     # save_dir=save_dir,
    #     name=f"{args.ckpt_path.split('/')[-1]}/{args.dataset_paths.split(',')[0].split('/')[-1]}",
    #     offline=False,
    #     # resume='allow'
    # )

    # Set up the PyTorch Lightning Trainer
    pl_trainer = PLTrainer(
        precision=int(getattr(model.config.trainer, "precision", 32)),
        # deterministic=True,  # Ensures reproducibility
        accelerator="gpu", devices=1,  # Testing is best on a single GPU
        # max_epochs=1,  # Set to 1 for quick testing
        logger=csv_logger,
        log_every_n_steps=1,
        # default_root_dir=checkpoint_dir_path,  # Use the same directory as the checkpoint
    )

    print("checkpoint_path", ckpt_path)
    print("save_dir", save_dir)

    dataset_path = args.dataset_path
    print("dataset_path", dataset_path)
    prep_data = args.prep_data
    dataloader = initialize_dataloader(
        model,
        dataset_path=dataset_path,
        prep_data=prep_data,
        max_samples=args.max_samples,
        num_workers=None,
    )

    # print("Current chunk_type for T2 readout:", model.model.t2_readout.pair_to_quadruple_feature_module.chunk_type)
    # if model.model.t2_readout.pair_to_quadruple_feature_module.chunk_type == 'oc':
    #     print("Retrying with 'vi' chunk_type for T2 readout...")
    #     model.model.t2_readout.pair_to_quadruple_feature_module.chunk_type = 'vi' # 'ocvi'

    # Test the model and capture results
    pl_trainer.test(model, dataloaders=dataloader)
    # Extract all energy_error values from CSV (robust to multi-step logging)
    test_model_energy_error = []
    try:
        metrics_csv = os.path.join(csv_logger.log_dir, "metrics.csv")
        assert os.path.isfile(metrics_csv) , f"Metrics CSV not found at {metrics_csv}"
        df = pd.read_csv(metrics_csv)
        series = df["test_model_energy_error"].dropna()
        if len(series) > 0:
            test_model_energy_error = series.tolist()
    except Exception as e:
        print(f"Failed reading test_model_energy_error from CSV: {e}")

    extended_evals = args.extended_evals
    if extended_evals:
        print("Running extended evaluations...")
        # CC cycle reduction tests
        reduction_result = cc_cycle_reduction_ml(model, dataloader, cc_settings=cc_settings_chemical_accuracy)
        # CC speedup tests
        speedup_result = ml_timing(model, dataloader)
        # CCSD dipole
        dipole_result = cc_dipole(model, dataloader)
        # RDM difference
        rdm_diff_result = cc_rdm_diff(model, dataloader)
    else:
        reduction_result = None
        speedup_result = None
        dipole_result = None
        rdm_diff_result = None


    energy_evals = args.energy_evals
    if energy_evals:
        print("Running energy evaluations...")
        energy_results = all_energy_evals(model, dataloader)

    data_to_save = {
        f"{timestamp}_eval_results": {
            "metadata": {
                "dataset_path": dataloader.dataset.dataset_path,
                "model_checkpoint": ckpt_path,
                "model_run_name": model.config["trainer"]["wandb"].get("wandb_run_name", "N/A"),
                "dataset_dirnames": {k: f"{dataloader.dataset.data_dir_prefix}{v}" for k, v in enumerate(dataloader.dataset.directory_indices)},
            },
            "test_model_energy_error": to_jsonable(test_model_energy_error),
            "cc_cycle_reduction": reduction_result if extended_evals else None,
            "cc_speedup": speedup_result if extended_evals else None,
            "cc_dipole": dipole_result if extended_evals else None,
            "cc_rdm_diff": rdm_diff_result if extended_evals else None,
            "energy_evaluations": energy_results if energy_evals else None,
        },
    }

    # save to json
    json_path = os.path.join(save_dir, "benchmark_result.json")
    # Load existing data if file exists, otherwise start with empty dict
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            existing_data = json.load(f)
    else:
        existing_data = {}

    # Merge new data with existing data
    existing_data.update(data_to_save)

    with open(json_path, 'w') as f:
        json.dump(existing_data, f, indent=4)
    print(f"Saved evaluation results to {json_path}")

if __name__ == "__main__":
    main()