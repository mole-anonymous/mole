import os
import random
from collections import deque

import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

import wandb
from egsmole.utils.logging_utils import calculate_batch_metrics_t1_t2
from egsmole.utils.loss_utils import initialize_loss_function
from egsmole.utils.norm_utils import denorm
from egsmole.utils.plotting_utils import plot_t2_distribution
from egsmole.utils.print_utils import print_with_time
import pytorch_lightning as pl
from pathlib import Path


class Trainer(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        self.seed = self.config.trainer.seed
        self.set_seed(self.seed)

        self.gradient_clip_val = self.config.trainer.get(
            "grad_norm_clipping_factor", None
        )
        self.previous_grad_norms = deque(maxlen=self.config.trainer.grad_norm_window)

        self.loss_function_t1, self.loss_function_t2 = initialize_loss_function(
            self.config
        )

        # this initialization will be repeated for first time training
        # self.avg_num_neighbors = getattr(self, "avg_num_neighbors", None)

        # if self.avg_num_neighbors is None:
        #     print("avg_num_neighbors not set, will be determined later")
        # else:
        #     print(f"Using avg_num_neighbors: {self.avg_num_neighbors}")

        self.avg_num_neighbors = getattr(
            getattr(
                getattr(self.config, "model", object()), "transformer_block_cfg", None
            ),
            "avg_num_neighbors",
            None,
        )
        # self.avg_num_neighbors = self.config.model.transformer_block_cfg.avg_num_neighbors
        print(f"Using avg_num_neighbors: {self.avg_num_neighbors}")

        self.model = instantiate(self.config.model)(
            avg_num_neighbors=self.avg_num_neighbors
        )
        if (
            hasattr(self.config.dataset, "dtype")
            and self.config.dataset.dtype == "float64"
        ):
            print("#########Using double precision for the model.")
            self.model.double()

        self.readout_type = self.config.trainer.readout_type
        self.readout_type_normed = self.readout_type + "_norm1"
        self.t1_readout_normed = "t1_ccsd_norm1"

        try:
            self.t1_loss_factor = float(
                getattr(self.config.trainer, "t1_loss_factor", 0.0)
            )
        except (TypeError, ValueError):
            self.t1_loss_factor = 0.0
        self.use_ground_truth_t1 = self.t1_loss_factor <= 0.0

        self.logger_metrics = [
            "loss",
            "model_error_t1",
            "model_real_error_t1",
            "model_percentage_error_t1",
            "model_real_max_loss_t1",
            "model_error_t2",
            "model_real_error_t2",
            "model_percentage_error_t2",
            "model_real_max_loss_t2",
            "mp2_real_error",
            "mp2_percentage_error",
            "model_energy_error",
            "model_energy_percentage_error",
            "mp2_energy_error",
            "mp2_energy_percentage_error",
            "target_energy_error",
        ]

    def forward(self, batch):
        return self.model(batch)

    def calculate_loss(self, outputs_t1, outputs_t2, batch):
        weight_t1 = torch.prod(torch.tensor(batch["t1_ccsd"].shape[1:3]), dim=-1)
        weight_t2 = torch.prod(torch.tensor(batch["t2_ccsd"].shape[1:5]), dim=-1)
        targets_t1 = batch[self.t1_readout_normed]
        targets_t2 = batch[self.readout_type_normed]
        loss_value = self.loss_function_t2(
            outputs_t2,
            targets_t2,
            num_amplitudes=weight_t2,
            integral_2p=batch["integral_2p"],
        )
        loss_value += self.t1_loss_factor * self.loss_function_t1(
            outputs_t1, targets_t1, num_amplitudes=weight_t1
        )
        return loss_value

    def calculate_metrics(self, outputs_t1, outputs_t2, batch, loss_value):
        weight_t1 = torch.prod(torch.tensor(batch["t1_ccsd"].shape[1:3]), dim=-1)
        weight_t2 = torch.prod(torch.tensor(batch["t2_ccsd"].shape[1:5]), dim=-1)
        real_targets_t2, real_outputs_t2, real_targets_t1, real_outputs_t1 = (
            self.get_real_target_real_outputs(outputs_t1, outputs_t2, batch)
        )
        targets_t1 = batch[self.t1_readout_normed]
        targets_t2 = batch[self.readout_type_normed]
        batch_metrics = calculate_batch_metrics_t1_t2(
            loss_value,
            targets_t1,
            real_targets_t1,
            outputs_t1,
            real_outputs_t1,
            weight_t1,
            targets_t2,
            real_targets_t2,
            outputs_t2,
            real_outputs_t2,
            weight_t2,
            batch,
            use_ground_truth_t1=self.use_ground_truth_t1,
        )
        return batch_metrics

    def training_step(self, batch, batch_idx):
        outputs_t1, outputs_t2 = self(batch)
        loss_value = self.calculate_loss(outputs_t1, outputs_t2, batch)

        # logging business (consider commenting out during training):
        with torch.no_grad():
            batch_metrics = self.calculate_metrics(
                outputs_t1.detach(),
                outputs_t2.detach(),
                batch,
                loss_value.detach(),
            )
        train_metrics = {
            f"train_{metric_name}": batch_metrics[metric_name]
            for metric_name in self.logger_metrics
        }
        self.log_dict(
            train_metrics, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )

        return loss_value

    def on_train_epoch_end(self):
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", lr)
        if (
            self.config.trainer.wandb.log_parameters
            or self.config.trainer.wandb.log_gradients
        ):
            # Log parameters and gradients at the end of each epoch
            self.log_parameters_and_gradients()

    def validation_step(self, batch, batch_idx):
        outputs_t1, outputs_t2 = self(batch)
        loss_value = self.calculate_loss(outputs_t1, outputs_t2, batch)

        # logging business
        batch_metrics = self.calculate_metrics(
            outputs_t1, outputs_t2, batch, loss_value
        )
        val_metrics = {
            f"val_{metric_name}": batch_metrics[metric_name]
            for metric_name in self.logger_metrics
        }
        self.log_dict(
            val_metrics, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True
        )

        if (
            self.config.trainer.wandb.log_images
            and batch_idx == 0
            and getattr(self.trainer, "is_global_zero", True)
        ):
            with torch.no_grad():
                real_targets_t2, real_outputs_t2, _, _ = (
                    self.get_real_target_real_outputs(
                        outputs_t1.detach(), outputs_t2.detach(), batch
                    )
                )
                fig = plot_t2_distribution(real_outputs_t2, real_targets_t2)
            try:
                self.logger.experiment.log({"T2 Distribution": wandb.Image(fig)})
            finally:
                plt.close(fig)
        return loss_value

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        outputs_t1, outputs_t2 = self(batch)
        loss_value = self.calculate_loss(outputs_t1, outputs_t2, batch)

        # logging business
        batch_metrics = self.calculate_metrics(
            outputs_t1, outputs_t2, batch, loss_value
        )
        test_metrics = {
            f"test_{metric_name}": batch_metrics[metric_name]
            for metric_name in self.logger_metrics
        }
        self.log_dict(
            test_metrics, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True
        )
        return loss_value

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        outputs_t1, outputs_t2 = self(batch)
        real_targets_t2, real_outputs_t2, real_targets_t1, real_outputs_t1 = (
            self.get_real_target_real_outputs(outputs_t1, outputs_t2, batch)
        )
        return real_outputs_t1, real_outputs_t2

    def configure_optimizers(self):
        base_lr = self.config.trainer.base_lr
        # Adjust learning rate for distributed training if specified
        world_size = getattr(self.trainer, "world_size", 1)
        print(f"Using world size: {world_size}")
        print(
            f"mulltiplying base_lr by world_size: {base_lr} -> {base_lr * world_size}"
        )
        base_lr = base_lr * world_size
        weight_decay = self.config.trainer.weight_decay
        optimizer_class = getattr(torch.optim, self.config.trainer.optimizer)
        optimizer = optimizer_class(
            self.model.parameters(), lr=base_lr, weight_decay=weight_decay
        )
        scheduler_class = getattr(
            torch.optim.lr_scheduler, self.config.trainer.scheduler.type
        )
        scheduler_params = {
            k: v for k, v in self.config.trainer.scheduler.params.items() if k != "type"
        }
        scheduler = scheduler_class(optimizer, **scheduler_params)
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": "val_model_energy_percentage_error",
        }

    def train_dataloader(self):
        return self.initialize_dataloader(
            self.train_dataset, shuffle=self.config.trainer.shuffle
        )

    def val_dataloader(self):
        return self.initialize_dataloader(self.valid_dataset, shuffle=False)

    def test_dataloader(self):
        return self.initialize_dataloader(self.test_dataset, shuffle=False)

    def initialize_dataloader(self, dataset, shuffle):
        collate_fn = (
            dataset.custom_collate_fn if hasattr(dataset, "custom_collate_fn") else None
        )
        # in case we pass subset instead of dataset:
        collate_fn = (
            dataset.dataset.custom_collate_fn
            if hasattr(dataset, "dataset")
            and hasattr(dataset.dataset, "custom_collate_fn")
            else collate_fn
        )
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.trainer.batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=self.config.trainer.num_workers,
            pin_memory=self.config.trainer.pin_memory,
            prefetch_factor=self.config.trainer.prefetch_factor if self.config.trainer.num_workers > 0 else None,
            persistent_workers=self.config.trainer.get("persistent_workers", False) if self.config.trainer.num_workers > 0 else False,
        )
        return dataloader

    def set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Ensure deterministic behavior
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def initialize_stratified_dataset(self):
        from collections import defaultdict

        from torch.utils.data import Subset

        def extract_molecule_kind(file_path):
            file_name = os.path.basename(file_path)
            molecule_kind = file_name.split("_")[0]  # Extract molecule kind
            return molecule_kind

        molecule_groups = defaultdict(list)

        for idx, file_path in enumerate(self.dataset.file_list):
            molecule_kind = extract_molecule_kind(file_path)
            molecule_groups[molecule_kind].append(
                (idx, file_path)
            )  # Store (index, file_path)

        def split_by_fixed_pattern(indices):
            train_indices, val_indices, test_indices = [], [], []

            for i, (idx, _) in enumerate(indices):
                position = i % 10  # Check the position in the group of 10
                if position in {0, 1, 2, 3, 5, 6, 7, 8}:  # 8 out of 10 go to train
                    train_indices.append(idx)
                elif position == 4:  # 1 out of 10 goes to validation
                    val_indices.append(idx)
                elif position == 9:  # 1 out of 10 goes to test
                    test_indices.append(idx)

            return train_indices, val_indices, test_indices

        train_indices, val_indices, test_indices = [], [], []

        for molecule_kind, items in molecule_groups.items():
            items = sorted(items, key=lambda x: x[1])  # x[1] is the file path

            train_set, val_set, test_set = split_by_fixed_pattern(items)

            train_indices.extend(train_set)
            val_indices.extend(val_set)
            test_indices.extend(test_set)

        train_subset = Subset(self.dataset, train_indices)
        val_subset = Subset(self.dataset, val_indices)
        test_subset = Subset(self.dataset, test_indices)

        return train_subset, val_subset, test_subset

    def initialize_naive_datasets(self):
        dataset_len = len(self.dataset)
        if dataset_len < 3:
            print_with_time(
                "⚠️ Warning: dataset has less than 3 points. Using full data for training."
            )
            return self.dataset, self.dataset, self.dataset

        ratios = self.config.trainer.split_ratios
        train_size = max(1, int(ratios[0] * dataset_len))
        valid_size = max(1, int(ratios[1] * dataset_len))
        test_size = dataset_len - train_size - valid_size

        # Adjust to make total sum equal to dataset_len
        if test_size < 0:
            test_size = 0
            valid_size = dataset_len - train_size

        train_dataset, valid_dataset, test_dataset = random_split(
            self.dataset, [train_size, valid_size, test_size]
        )
        return train_dataset, valid_dataset, test_dataset

    def initialize_datasets(self, dataset=None):
        """
        Initializes datasets based on the configuration.
        """
        if dataset is not None:
            self.dataset = dataset

        if self.config.trainer.get("stratified", False):
            self.dataset = instantiate(self.config.dataset)
            self.train_dataset, self.valid_dataset, self.test_dataset = (
                self.initialize_stratified_dataset()
            )
        else:
            if self.config.trainer.get("mols", None) is not None:
                self.train_dataset, self.valid_dataset, self.test_dataset = (
                    self.initialize_mol_datasets()
                )
            else:
                self.dataset = instantiate(self.config.dataset)
                self.train_dataset, self.valid_dataset, self.test_dataset = (
                    self.initialize_naive_datasets()
                )

        self.is_overfit_mode = (
            self.config.trainer.overfit.overfit_mode if not None else False
        )
        if self.is_overfit_mode:
            idx = list(self.config.trainer.overfit.overfit_target)
            print_with_time(f"WARNING: Overfitting on index {idx}...")
            self.train_dataset = self.dataset[idx]

        if (
            hasattr(self.config.trainer, "save_splits")
            and self.config.trainer.save_splits
        ):
            default_splits_dir = str(Path(__file__).resolve().parents[2] / "splits")
            self._save_splits(
                self.train_dataset,
                self.valid_dataset,
                self.test_dataset,
                out_dir=self.config.trainer.get("splits_out_dir", default_splits_dir),
                force=self.config.trainer.get("force_overwrite_splits", True),
            )

        # self.ccsd_keys = {
        #     "base": self.config.trainer.readout_type,  # 't1_ccsd', 't2_ccsd', or 't2_diff'
        #     "norm": f"{self.config.trainer.readout_type}_norm1",
        #     "shape": f"{self.config.trainer.readout_type.split('_')[0]}_shape",  # 't1_shape' or 't2_shape'
        #     "mask": f"{self.config.trainer.readout_type.split('_')[0]}_mask",  # 't1_mask' or 't2_mask'
        # }
        # Dynamically set mean and std keys based on the readout type
        # task_type = self.ccsd_keys["base"]
        # mean_key: t2_ccsd_mean, t1_ccsd_mean, or t2_diff_mean
        # self.mean_key = f"{task_type}_mean"
        # self.std_key = f"{task_type}_var"
        # scale_key: t2_ccsd_var, t1_ccsd_var, or t2_diff_var
        # self.scale_key = f"{task_type}_scale"
        # self.std_value = getattr(self.dataset, self.std_key)

        self.t2_mean_key = f"{self.readout_type}_mean"
        self.t2_scale_key = f"{self.readout_type}_scale"

        self.mean_t2 = getattr(self.dataset, self.t2_mean_key)
        self.scale_t2 = getattr(self.dataset, self.t2_scale_key)

        self.mean_t1 = getattr(self.dataset, "t1_ccsd_mean")
        self.scale_t1 = getattr(self.dataset, "t1_ccsd_scale")

    def _save_splits(
        self, train_subset, val_subset, test_subset=None, out_dir="splits", force=True
    ):
        """
        Save split information (indices + file paths) in both txt (paths only) and json (metadata).
        """
        os.makedirs(out_dir, exist_ok=True)

        try:
            base_files = self.dataset.folder_table
            if isinstance(base_files, dict):
                base_files = list(base_files.keys())
            #     base_files = [base_files[k] for k in sorted(base_files.keys())]
        except Exception as e:
            print_with_time(f"Skipping split save: {e}")
            return

        try:
            train_idx = train_subset.indices
            val_idx = val_subset.indices
            test_idx = test_subset.indices if test_subset is not None else []
        except Exception as e:
            print_with_time(f"Skipping split save (index extraction failed): {e}")
            return

        # Convert to file paths
        train_files = [base_files[i] for i in train_idx]
        val_files = [base_files[i] for i in val_idx]
        test_files = [base_files[i] for i in test_idx]

        # Simple integrity checks
        total_unique = len(set(train_idx) | set(val_idx) | set(test_idx))
        if total_unique != len(train_idx) + len(val_idx) + len(test_idx):
            print_with_time("Warning: Overlapping indices between splits detected.")
        if len(base_files) < total_unique:
            print_with_time(
                "Warning: Split indices reference more entries than available files."
            )

        # Rich metadata
        metadata = {
            "method": "stratified"
            if self.config.trainer.get("stratified", False)
            else (
                "molecule"
                if self.config.trainer.get("mols", None) is not None
                else "naive_random"
            ),
            "seed": self.seed,
            "ratios": list(self.config.trainer.split_ratios)
            if hasattr(self.config.trainer, "split_ratios")
            else None,
            "counts": {
                "train": len(train_idx),
                "valid": len(val_idx),
                "test": len(test_idx),
            },
            "indices": {
                "train": train_idx,
                "valid": val_idx,
                "test": test_idx,
            },
            "files": {
                "train": train_files,
                "valid": val_files,
                "test": test_files,
            },
        }

        import json

        meta_name_split_initial = str(
            int(self.config.trainer.split_ratios[0] * 100)
        ) + str(int(self.config.trainer.split_ratios[1] * 100))
        meta_name = f"{meta_name_split_initial}_splits_metadata.json"
        meta_path = os.path.join(out_dir, meta_name)
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print_with_time(f"Wrote {meta_path}")

    def log_parameters_and_gradients(self):
        grad_norms = 0
        param_norms = 0

        if self.config.trainer.wandb.log_parameters:
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param_norm = param.norm(2).item()
                    grad_norm = (
                        param.grad.norm(2).item() if param.grad is not None else 0
                    )

                    # Accumulate norms
                    param_norms += param_norm**2
                    grad_norms += grad_norm**2

                    # Log individual parameter and gradient norms to Weights and Biases
                    self.log(f"{name}_param", param_norm)
                    self.log(f"{name}_grad", grad_norm)

        if self.config.trainer.wandb.log_gradients:
            # Compute total norms
            grad_norms = grad_norms**0.5
            param_norms = param_norms**0.5

            self.log("grad_norm", grad_norms)
            self.log("param_norm", param_norms)

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val, gradient_clip_algorithm
    ):
        # this method is not properly configured with pytorch-lightning, but works for now.

        # # To match old code, but actually useless right now..
        # if len(self.previous_grad_norms) == 0:
        #     self.previous_grad_norms.append(torch.tensor(sum(p.numel() for p in self.model.parameters())))

        # Compute total grad norm and update history
        total_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), float("inf")
        )
        # Store plain Python floats to avoid retaining CUDA tensors across steps.
        self.previous_grad_norms.append(float(total_norm.detach().item()))
        # Use median grad norm for clipping if enabled
        if self.gradient_clip_val is not None:
            median_grad_norm = torch.median(
                torch.tensor(list(self.previous_grad_norms), dtype=torch.float32)
            ).item()
            clip_value = median_grad_norm * (
                self.gradient_clip_val if self.gradient_clip_val is not None else 1.0
            )
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_value)

    def get_real_target_real_outputs(self, outputs_t1, outputs_t2, batch):
        # Note: Real here means the scaled/shifted values to the ``real'' distribution.

        # t2:
        real_outputs_t2 = denorm(outputs_t2, self.mean_t2, self.scale_t2)
        real_target_t2 = batch[self.readout_type]

        # for t2, shift by mp2 if t2_diff
        if self.readout_type == "t2_diff":
            real_outputs_t2 += batch["t2_mp2"]
            # Note: added the batch['t2_diff'] to avoid in-place modification
            real_target_t2 = batch[self.readout_type] + batch["t2_mp2"]

        # t1:
        real_outputs_t1 = denorm(outputs_t1, self.mean_t1, self.scale_t1)
        real_target_t1 = batch["t1_ccsd"]

        return real_target_t2, real_outputs_t2, real_target_t1, real_outputs_t1

    # Persist custom state like avg_num_neighbors and grad history
    def on_save_checkpoint(self, checkpoint):
        checkpoint["avg_num_neighbors"] = getattr(self, "avg_num_neighbors", None)
        checkpoint["previous_grad_norms"] = list(self.previous_grad_norms)
        checkpoint["grad_norm_window"] = self.previous_grad_norms.maxlen

        checkpoint["mean_t2"] = self.mean_t2
        checkpoint["scale_t2"] = self.scale_t2
        checkpoint["mean_t1"] = self.mean_t1
        checkpoint["scale_t1"] = self.scale_t1

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("avg_num_neighbors") is not None:
            print(
                "Loading avg_num_neighbors from checkpoint:",
                checkpoint["avg_num_neighbors"],
            )
            self.avg_num_neighbors = checkpoint["avg_num_neighbors"]
        else:
            print_with_time(
                "No avg_num_neighbors found in checkpoint, initializing from dataset."
            )
        maxlen = checkpoint.get(
            "grad_norm_window", self.config.trainer.grad_norm_window
        )
        self.previous_grad_norms = deque(
            checkpoint.get("previous_grad_norms", []), maxlen=maxlen
        )

        self.mean_t2 = checkpoint.get("mean_t2", None)
        self.scale_t2 = checkpoint.get("scale_t2", None)
        self.mean_t1 = checkpoint.get("mean_t1", None)
        self.scale_t1 = checkpoint.get("scale_t1", None)

    def setup_model(self, stage=None):
        """Sets up the model for training or inference.
        For training, initialize_datasetts should run first!

        Args:
            stage (_type_, optional): The stage of the training process (e.g., "fit", "validate", "test"). Defaults to None. (doesn't do anything right now)
        """

        # Determine avg_num_neighbors only from the training dataset, and save for val/test/inference
        # self.avg_num_neighbors = getattr(getattr(self.config, 'model', object()), 'avg_num_neighbors', None)
        # self.avg_num_neighbors = getattr(self, 'avg_num_neighbors', None)
        # if self.avg_num_neighbors is None:
        try:
            if hasattr(self.train_dataset, "indices") and hasattr(
                self.train_dataset, "dataset"
            ):
                self.avg_num_neighbors = (
                    self.train_dataset.dataset.compute_avg_n_neighbors(
                        self.train_dataset.indices
                    )
                )
            elif hasattr(
                self.train_dataset, "compute_avg_n_neighbors"
            ):  # in case some custom dataset, which is not "Subset"
                self.avg_num_neighbors = self.train_dataset.compute_avg_n_neighbors()
            else:
                # Fallback to full dataset
                self.avg_num_neighbors = self.dataset.compute_avg_n_neighbors()
        except Exception as e:
            print_with_time(
                f"Failed to compute avg_num_neighbors from train split, falling back to dataset: {e}"
            )
            self.avg_num_neighbors = self.dataset.compute_avg_n_neighbors()
        # Store it back into config so future resumes/inference reuse the same value
        try:
            # self.config.model.transformer_block_cfg.avg_num_neighbors = self.avg_num_neighbors
            self.hparams[
                "config"
            ].model.transformer_block_cfg.avg_num_neighbors = float(
                self.avg_num_neighbors
            )
        except Exception:
            pass

        print(f"Setting up model with avg_num_neighbors: {self.avg_num_neighbors}")
        self.model = instantiate(self.config.model)(
            avg_num_neighbors=self.avg_num_neighbors
        )
        if (
            hasattr(self.config.dataset, "dtype")
            and self.config.dataset.dtype == "float64"
        ):
            print("#########Using double precision for the model.")
            self.model.double()

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        if self.config.trainer.process_data_on_device:
            batch = self.process_batch(batch)
        return batch

    def on_before_batch_transfer(self, batch, dataloader_idx: int):
        if not self.config.trainer.process_data_on_device:
            batch = self.process_batch(batch)
        return batch

    def process_batch(self, batch):
        # Compute derived data
        batch["t2_diff"] = batch["t2_ccsd"] - batch["t2_mp2"]

        # Compute normalized values
        batch["t1_ccsd_norm1"] = (batch["t1_ccsd"] - self.mean_t1) / self.scale_t1

        # currently not used
        # batch["t2_ccsd_norm1"] = (
        #     batch["t2_ccsd"] - self.t2_ccsd_mean
        # ) / self.t2_ccsd_scale
        # batch["t2_diff_norm1"] = (
        #     batch["t2_diff"] - self.mean_t2
        # ) / self.scale_t2

        # general for any readout type:
        batch[self.readout_type_normed] = (
            batch[self.readout_type] - self.mean_t2
        ) / self.scale_t2

        return batch
