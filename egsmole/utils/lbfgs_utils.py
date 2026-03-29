import torch
from torch.optim import LBFGS
from typing import Optional, Callable, Dict, Any

# Optional dependency: tqdm for progress bars
try:
    from tqdm.auto import tqdm  # type: ignore

    def _progress(sequence, **kwargs):
        return tqdm(sequence, **kwargs)

except ModuleNotFoundError:  # pragma: no cover

    def _progress(sequence, **kwargs):  # type: ignore
        # Fallback to plain iterator if tqdm is absent
        return sequence

__all__ = [
    "build_lbfgs",
    "make_lbfgs_closure",
    "polish_with_lbfgs",
]

def build_lbfgs(model: torch.nn.Module, lr: float = 1.0, history_size: int = 200, max_iter: int = 20) -> LBFGS:
    """Return a PyTorch LBFGS optimiser configured similarly to MACE."""
    return LBFGS(
        model.parameters(),
        lr=lr,
        history_size=history_size,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )


def _count_batch_items(batch: Dict[str, Any]) -> int:
    """Best-effort attempt to count logical items in a batch for weighting."""
    # Many egsmole datasets store per-molecule shapes; default to batch size 1.
    if isinstance(batch, dict):
        # Try a common key first.
        for key in ("num_graphs", "t2_ccsd", "t1_ccsd"):
            if key in batch and torch.is_tensor(batch[key]):
                return batch[key].shape[0]
    return 1


# -----------------------------------------------------------------------------
# Device helpers
# -----------------------------------------------------------------------------


def _move_to_device(obj: Any, device: torch.device):  # type: ignore
    """Recursively move tensors (or objects with a `.to` method) onto *device*.

    Handles arbitrarily nested structures composed of dict / list / tuple. Non-tensor
    objects are left untouched unless they expose a `.to` method (e.g., PyG `Data`).
    """
    if torch.is_tensor(obj):
        return obj.to(device)
    # Objects from PyTorch Geometric or alike often implement `.to(device)`.
    if hasattr(obj, "to") and callable(getattr(obj, "to")) and not isinstance(obj, (list, tuple, dict)):
        try:
            return obj.to(device)
        except Exception:  # noqa: BLE001 – best-effort
            pass

    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    return obj


# noqa: C901
def make_lbfgs_closure(
    model: torch.nn.Module,
    optimizer: LBFGS,
    loss_fn: Callable[[Any], torch.Tensor],
    data_loader,
    device: torch.device,
    avg_loss: bool = True,
    verbose: bool = False,
    eval_bar=None,
):
    """Create a full-dataset closure that LBFGS can repeatedly call.

    Args:
        model: The LightningModule or nn.Module with a `calculate_loss` method.
        optimizer: The LBFGS instance (needed so we can call `zero_grad`).
        loss_fn: Function taking (model, batch) → loss tensor. This indirection lets
            callers supply either a bound method or a lambda.
        data_loader: Full-batch DataLoader (no shuffle).
        device: Target device.
        avg_loss: If true, loss is weighted so the closure returns the *mean*.
    """
    # Count samples once for proper averaging (robust to Subset datasets).
    try:
        n_samples = len(data_loader.dataset)
    except Exception:
        n_samples = None

    def closure():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros([], dtype=torch.float32, device=device)

        # Update closure evaluation progress bar (if provided) once per call
        if eval_bar is not None and verbose:
            eval_bar.update(1)

        iterator = _progress(
            data_loader,
            leave=False,
            disable=not verbose,
            position=(eval_bar.pos + 1) if (eval_bar is not None and verbose) else None,
        )

        for batch in iterator:
            # Recursively move everything relevant onto the target device
            batch = _move_to_device(batch, device)
            loss = loss_fn(batch)
            if avg_loss and n_samples is not None:
                # Weight to mean loss per sample.
                batch_items = _count_batch_items(batch)
                loss = loss * (batch_items / n_samples)
            total_loss += loss
            loss.backward()
        return total_loss

    return closure


def polish_with_lbfgs(
    model,
    train_loader,
    wandb_logger=None,
    ema: Optional[torch.optim.swa_utils.AveragedModel] = None,
    num_epochs: int = 3,
    lr: float = 1.0,
    history_size: int = 200,
    max_iter: int = 20,
    verbose: bool = False,
):
    """Run a full-batch LBFGS polish pass.

    Args:
        model: A LightningModule derived from egsmole.trainer.trainer.Trainer.
        train_loader: Full-batch DataLoader over the *entire* training set.
        wandb_logger: Optional WandB logger (needs `.log()` method).
        ema: If provided, call `ema.update_parameters(model)` after each step.
        num_epochs: Number of LBFGS epochs.
        lr, history_size, max_iter: LBFGS hyper-parameters.
    """
    device = next(model.parameters()).device
    optimizer = build_lbfgs(model, lr=lr, history_size=history_size, max_iter=max_iter)

    # Prepare a simple loss function wrapper to reuse model.calculate_loss.
    def loss_fn(batch):
        outputs_t1, outputs_t2 = model(batch)
        return model.calculate_loss(outputs_t1, outputs_t2, batch)

    epoch_iter = _progress(range(num_epochs), desc="LBFGS epochs", disable=not verbose)

    for epoch in epoch_iter:
        # Progress bar for closure evaluations within this epoch
        if verbose:
            eval_bar = tqdm(total=max_iter, desc=f"epoch {epoch} evals", position=1, leave=False)
        else:
            eval_bar = None

        # We recreate the closure each epoch so it can reference the new eval_bar
        closure = make_lbfgs_closure(
            model,
            optimizer,
            loss_fn,
            train_loader,
            device,
            verbose=verbose,
            eval_bar=eval_bar,
        )

        loss = optimizer.step(closure)

        # Close the eval_bar cleanly
        if verbose:
            eval_bar.close()

        loss_value = loss.detach().item()

        if ema is not None:
            ema.update_parameters(getattr(model, "model", model))

        if wandb_logger is not None:
            if hasattr(wandb_logger, "log_metrics"):
                wandb_logger.log_metrics({"lbfgs_loss": loss_value}, step=epoch)
            else:
                run = getattr(wandb_logger, "experiment", wandb_logger)
                if hasattr(run, "log") and callable(run.log):
                    run.log({"lbfgs_epoch": epoch, "lbfgs_loss": loss_value})

        if verbose:
            epoch_iter.set_postfix(loss=loss_value)

    return loss_value

