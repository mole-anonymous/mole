import torch
import pytorch_lightning as pl


class EMA(pl.Callback):
    def __init__(self, decay: float = 0.99, every_n_steps: int = 1, cpu_offload: bool = False, validate_original_weights: bool = False):
        super().__init__()
        self.decay = float(decay)
        self.every_n_steps = int(every_n_steps)
        self.cpu_offload = bool(cpu_offload)
        self.validate_original_weights = bool(validate_original_weights)
        self._ema_model = None
        self._backup_state_dict = None

    @torch.no_grad()
    def _ema_avg_fn(self, averaged_param: torch.Tensor, model_param: torch.Tensor, num_averaged: int) -> torch.Tensor:
        averaged_param.mul_(self.decay).add_(model_param, alpha=1.0 - self.decay)
        return averaged_param

    def setup(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        if self._ema_model is None:
            # Track the underlying model inside the LightningModule
            target_model = getattr(pl_module, "model", pl_module)
            self._ema_model = torch.optim.swa_utils.AveragedModel(target_model, avg_fn=self._ema_avg_fn)
            if self.cpu_offload:
                self._ema_model.to(torch.device("cpu"))
            else:
                self._ema_model.to(pl_module.device)

    @torch.no_grad()
    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx: int) -> None:
        if self._ema_model is None:
            return
        if self.every_n_steps <= 0:
            return
        # global_step is incremented after optimizer step; update EMA at the desired cadence
        step = trainer.global_step
        if (step + 1) % self.every_n_steps == 0:
            target_model = getattr(pl_module, "model", pl_module)
            self._ema_model.update_parameters(target_model)

    @torch.no_grad()
    def _swap_to_ema(self, pl_module: pl.LightningModule) -> None:
        if self._ema_model is None:
            return
        target_model = getattr(pl_module, "model", pl_module)
        # Backup current weights
        self._backup_state_dict = {k: v.detach().clone() for k, v in target_model.state_dict().items()}
        # Load EMA weights
        target_model.load_state_dict(self._ema_model.module.state_dict(), strict=True)

    @torch.no_grad()
    def _restore_from_backup(self, pl_module: pl.LightningModule) -> None:
        if self._backup_state_dict is None:
            return
        target_model = getattr(pl_module, "model", pl_module)
        target_model.load_state_dict(self._backup_state_dict, strict=True)
        self._backup_state_dict = None

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self.validate_original_weights:
            self._swap_to_ema(pl_module)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self.validate_original_weights:
            self._restore_from_backup(pl_module)

    def on_test_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self.validate_original_weights:
            self._swap_to_ema(pl_module)

    def on_test_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self.validate_original_weights:
            self._restore_from_backup(pl_module)


