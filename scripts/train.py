import hydra
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer as PLTrainer
from pytorch_lightning.loggers import WandbLogger
from egsmole.trainer.trainer import Trainer  # your LightningModule
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, StochasticWeightAveraging
from egsmole.trainer.ema_callback import EMA
from pytorch_lightning.profilers import PyTorchProfiler

import wandb

import os
import torch
from pathlib import Path

config_path = str(Path(__file__).resolve().parents[1] / "configs")


@hydra.main(version_base="1.3.2", config_path=config_path, config_name="default")
def main(config: DictConfig):
    # for debugging:
    # print(OmegaConf.to_yaml(config))

    # Use file_system sharing strategy to avoid ancillary data failures in pin_memory paths
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass

    run_id = None
    resume_dir = getattr(config.trainer, "resume_dir", None)
    should_resume = bool(resume_dir)

    if should_resume:
        try:
            model = Trainer.load_from_checkpoint(os.path.join(config.trainer.resume_dir, "last.ckpt"))
            model.initialize_datasets()
            save_dir = config.trainer.resume_dir
        except Exception as e:
            print(f"Error loading model from {config.trainer.resume_dir}: {e}")
            print("Initializing model from config instead...")
            should_resume = False

    if not should_resume:
        print("Starting training from scratch...")
        model = Trainer(config)
        model.initialize_datasets()
        model.setup_model()
        # model.save_hyperparameters()
        save_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    
    if should_resume:
        run_id_file = os.path.join(save_dir, "run_id")
        if os.path.exists(run_id_file):
            with open(run_id_file, "r") as f:
                run_id = f.read().strip()
            print(f"Resuming training from run_id: {run_id}")
    
    # Set up WandB logger if desired
    wandb_logger = WandbLogger(
        project=config.trainer.wandb.project_name,
        settings=wandb.Settings(init_timeout=300),
        config=OmegaConf.to_container(
                config, resolve=True, throw_on_missing=True
            ),
        save_dir=save_dir,
        name=config.trainer.wandb.wandb_run_name,
        offline=(config.trainer.wandb.wandb_mode == "offline"),
        id=run_id if run_id is not None else None,
        resume='allow'
    )

    # Create a text file called run_id if it doesn't exist
    run_id_file = os.path.join(save_dir, "run_id")
    if not os.path.exists(run_id_file):
        run_id = wandb_logger.experiment.id
        with open(run_id_file, "w") as f:
            f.write(str(run_id))

    callbacks = [
        ModelCheckpoint(
            dirpath=save_dir,
            filename="best_val_model",
            monitor="val_model_energy_percentage_error",
            mode="min",
            # save_top_k=3,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval='epoch'),
    ]

    # Optionally add Stochastic Weight Averaging (SWA)
    if getattr(config.trainer, "swa", None) and config.trainer.swa.enable:
        swa_callback = StochasticWeightAveraging(
            swa_lrs=config.trainer.swa.swa_lrs,
            swa_epoch_start=config.trainer.swa.swa_epoch_start,
            annealing_epochs=config.trainer.swa.annealing_epochs,
            annealing_strategy=config.trainer.swa.annealing_strategy,
        )
        callbacks.append(swa_callback)

    # Optionally add Exponential Moving Average (EMA) of weights
    if getattr(config.trainer, "ema", None) and config.trainer.ema.enable:
        ema_callback = EMA(
            decay=config.trainer.ema.decay,
            every_n_steps=config.trainer.ema.every_n_steps,
            cpu_offload=config.trainer.ema.cpu_offload,
            validate_original_weights=config.trainer.ema.validate_original_weights,
        )
        callbacks.append(ema_callback)

    # Set up the PyTorch Lightning Trainer
    pl_trainer = PLTrainer(
        max_epochs=config.trainer.num_epochs,
        precision=int(getattr(config.trainer, "precision", 32)),
        # optional, if you want to limit training time
        max_time={'hours': config.trainer.max_time} if config.trainer.max_time is not None else None, 
        logger=wandb_logger,
        deterministic=True,  # Ensures reproducibility
        callbacks=callbacks,
        # strategy="ddp_find_unused_parameters_true",
        # save_dir=save_dir,
        # accelerator="gpu", devices=1,  # Uncomment if you want to force GPU
        # log_every_n_steps=1, # default is 50, set to 1 for more frequent logging
    )

    # Fit the model
    pl_trainer.fit(model, 
                   ckpt_path='last' if should_resume else None,  # Load the last checkpoint if resuming
                   )

    # ---------------- LBFGS polish phase -----------------
    if getattr(config.trainer, "lbfgs", None) and config.trainer.lbfgs.enable:
        from egsmole.utils.lbfgs_utils import polish_with_lbfgs

        # Retrieve checkpoint path
        checkpoint_callback = next(
            cb for cb in callbacks if isinstance(cb, ModelCheckpoint)
        )
        best_ckpt_path = checkpoint_callback.best_model_path
        # Resolve checkpoint path in priority order:
        # 1. Explicit lbfgs.ckpt_path override
        # 2. Best model path from ModelCheckpoint callback (if any)
        # 3. "best_val_model.ckpt" or "last.ckpt" inside save_dir
        ckpt_path = config.trainer.lbfgs.ckpt_path
        if not ckpt_path:
            print(f"[LBFGS] No checkpoint in LBFGS config: {config.trainer.lbfgs.ckpt_path}")
            ckpt_path = best_ckpt_path
        if not ckpt_path:
            print(f"[LBFGS] No checkpoint in checkpoint callback: {checkpoint_callback.best_model_path}")
            # Try common filenames inside save_dir
            for candidate in ("best_val_model.ckpt", "last.ckpt"):
                candidate_path = os.path.join(save_dir, candidate)
                if os.path.isfile(candidate_path):
                    ckpt_path = candidate_path
                    break
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"Could not locate a checkpoint to polish in. Provide trainer.lbfgs.ckpt_path or run SGD phase first."
            )
        print(f"\n[LBFGS] Loading checkpoint for polishing: {ckpt_path}\n")

        # Reload model from checkpoint to avoid optimiser state contamination
        model_lbfgs = Trainer.load_from_checkpoint(ckpt_path, config=config)

        # Move to GPU if available and requested
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_lbfgs.to(target_device)

        # Build full-batch loader (no shuffle)
        full_train_loader = model_lbfgs.initialize_dataloader(
            model_lbfgs.train_dataset,
            shuffle=False,
        )

        # Determine EMA object to keep updating (if requested and exists)
        ema_callback = next(
            (cb for cb in callbacks if isinstance(cb, EMA)), None
        )
        ema_model = None
        if config.trainer.lbfgs.use_ema and ema_callback is not None:
            ema_model = ema_callback._ema_model
            if ema_model is None:
                # EMA callback may not have initialised yet; force setup
                ema_callback.setup(pl_trainer, model_lbfgs, stage="fit")
                ema_model = ema_callback._ema_model

        # Run polish
        final_lbfgs_loss = polish_with_lbfgs(
            model_lbfgs,
            full_train_loader,
            wandb_logger=wandb_logger,
            ema=ema_model,
            num_epochs=config.trainer.lbfgs.num_epochs,
            lr=config.trainer.lbfgs.lr,
            history_size=config.trainer.lbfgs.history_size,
            max_iter=config.trainer.lbfgs.max_iter,
            verbose=config.trainer.lbfgs.get("verbose", False),
        )

        print(f"[LBFGS] Finished polishing. Final loss: {final_lbfgs_loss:.6f}")

        # Validate & test with Lightning to record full metrics & callbacks
        pl_trainer.validate(model_lbfgs, dataloaders=model_lbfgs.val_dataloader())
        pl_trainer.test(model_lbfgs, dataloaders=model_lbfgs.test_dataloader())

        # Save polished checkpoint
        polished_ckpt = os.path.join(save_dir, "lbfgs_polished.ckpt")
        pl_trainer.save_checkpoint(polished_ckpt)
        print(f"[LBFGS] Saved polished checkpoint to {polished_ckpt}\n")

if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()