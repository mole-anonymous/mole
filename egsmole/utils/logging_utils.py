import torch

from egsmole.utils.cc_utils import calculate_ccsd_energy
from egsmole.utils.loss_utils import calculate_percentage_error


def calculate_batch_metrics(
    loss, targets, real_targets, outputs, real_outputs, weight, batch
):
    """
    Calculate all batch metrics for logging and return as a dict.
    Args:
        loss (torch.Tensor): Loss value.
        targets (torch.Tensor): Targets tensor.
        real_targets (torch.Tensor): Real targets tensor.
        outputs (torch.Tensor): Model outputs.
        real_outputs (torch.Tensor): Real model outputs.
        batch (dict): Batch data.
        weight (torch.Tensor): Weight (number of values excluding padded zeros) tensor.
    Returns:
        dict: Dictionary containing all batch metrics.

    Note:
        - Real here means the outputs are denormalized (aka shifted/scaled to original).
        - The model error is the MAE loss.
        - The model real error is the MAE loss after denormalization (aka shifting/scaling).
        - The model energy error uses t1 (from dataset) and t2 (from model) to calculate the CCSD energy.
    """
    mae_loss = (
        torch.nn.functional.l1_loss(outputs, targets, reduction="none")
        .flatten(1)
        .sum(dim=-1)
    )

    model_error = (mae_loss / weight).mean(-1)

    real_mae_loss_elementwise = torch.nn.functional.l1_loss(
        real_outputs, real_targets, reduction="none"
    )
    max_real_mae_loss = real_mae_loss_elementwise.flatten(1).max()
    model_percentage_error = calculate_percentage_error(
        real_mae_loss_elementwise, real_targets, weight
    )

    real_mae_loss = real_mae_loss_elementwise.flatten(1).sum(dim=-1)
    model_real_error = (real_mae_loss / weight).mean(-1)

    model_energy = calculate_ccsd_energy(
        batch["t1_ccsd"], real_outputs, batch["integral_2p"]
    )
    target_energy = calculate_ccsd_energy(
        batch["t1_ccsd"], real_targets, batch["integral_2p"]
    )
    model_energy_error_batchwise = torch.abs(batch["e_corr_ccsd"] - model_energy)
    model_energy_error = model_energy_error_batchwise.mean()
    model_energy_percentage_error = torch.abs(
        model_energy_error_batchwise / batch["e_corr_ccsd"]
    ).mean()
    target_energy_error_batchwise = torch.abs(batch["e_corr_ccsd"] - target_energy)
    target_energy_error = target_energy_error_batchwise.mean()

    ## now calculate MP2 metrics
    mp2_mae_loss_elementwise = torch.nn.functional.l1_loss(
        batch["t2_mp2"], batch["t2_ccsd"], reduction="none"
    )
    mp2_mae_loss = mp2_mae_loss_elementwise.flatten(1).sum(dim=-1)
    mp2_real_error = (mp2_mae_loss / weight).mean(-1)
    mp2_percentage_error = calculate_percentage_error(
        mp2_mae_loss_elementwise, batch["t2_ccsd"], weight
    )

    mp2_energy_error_batchwise = torch.abs(batch["e_corr_ccsd"] - batch["e_corr_mp2"])
    mp2_energy_error = mp2_energy_error_batchwise.mean()
    mp2_energy_percentage_error = torch.abs(
        mp2_energy_error_batchwise / batch["e_corr_ccsd"]
    ).mean()

    return {
        "loss": loss.detach().clone(),
        "model_error": model_error.detach().clone(),
        "model_real_error": model_real_error.detach().clone(),
        "model_percentage_error": model_percentage_error.detach().clone(),
        "mp2_real_error": mp2_real_error.detach().clone(),
        "mp2_percentage_error": mp2_percentage_error.detach().clone(),
        "model_energy_error": model_energy_error.detach().clone(),
        "model_energy_percentage_error": model_energy_percentage_error.detach().clone(),
        "mp2_energy_error": mp2_energy_error.detach().clone(),
        "mp2_energy_percentage_error": mp2_energy_percentage_error.detach().clone(),
        "target_energy_error": target_energy_error.detach().clone(),
    }


def calculate_batch_metrics_t1_t2(
    loss,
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
    use_ground_truth_t1=False,
):
    """
    Calculate all batch metrics for logging and return as a dict.
    Args:
        loss (torch.Tensor): Loss value.
        targets (torch.Tensor): Targets tensor.
        real_targets (torch.Tensor): Real targets tensor.
        outputs (torch.Tensor): Model outputs.
        real_outputs (torch.Tensor): Real model outputs.
        batch (dict): Batch data.
        weight (torch.Tensor): Weight (number of values excluding padded zeros) tensor.
    Returns:
        dict: Dictionary containing all batch metrics.

    Note:
        - Real here means the outputs are denormalized (aka shifted/scaled to original).
        - The model error is the MAE loss.
        - The model real error is the MAE loss after denormalization (aka shifting/scaling).
        - The model energy error uses t1 (from dataset) and t2 (from model) to calculate the CCSD energy.
    """
    mae_loss_t1 = (
        torch.nn.functional.l1_loss(outputs_t1, targets_t1, reduction="none")
        .flatten(1)
        .sum(dim=-1)
    )
    mae_loss_t2 = (
        torch.nn.functional.l1_loss(outputs_t2, targets_t2, reduction="none")
        .flatten(1)
        .sum(dim=-1)
    )

    model_error_t1 = (mae_loss_t1 / weight_t1).mean(-1)
    model_error_t2 = (mae_loss_t2 / weight_t2).mean(-1)

    real_mae_loss_elementwise_t1 = torch.nn.functional.l1_loss(
        real_outputs_t1, real_targets_t1, reduction="none"
    )
    real_mae_loss_elementwise_t2 = torch.nn.functional.l1_loss(
        real_outputs_t2, real_targets_t2, reduction="none"
    )

    model_real_max_loss_t1 = real_mae_loss_elementwise_t1.flatten(1).max()
    model_real_max_loss_t2 = real_mae_loss_elementwise_t2.flatten(1).max()

    model_percentage_error_t1 = calculate_percentage_error(
        real_mae_loss_elementwise_t1, real_targets_t1, weight_t1
    )
    model_percentage_error_t2 = calculate_percentage_error(
        real_mae_loss_elementwise_t2, real_targets_t2, weight_t2
    )

    real_mae_loss_t1 = real_mae_loss_elementwise_t1.flatten(1).sum(dim=-1)
    real_mae_loss_t2 = real_mae_loss_elementwise_t2.flatten(1).sum(dim=-1)

    model_real_error_t1 = (real_mae_loss_t1 / weight_t1).mean(-1)
    model_real_error_t2 = (real_mae_loss_t2 / weight_t2).mean(-1)

    if use_ground_truth_t1:
        model_energy = calculate_ccsd_energy(
            batch["t1_ccsd"], real_outputs_t2, batch["integral_2p"]
        )
    else:
        model_energy = calculate_ccsd_energy(
            real_outputs_t1, real_outputs_t2, batch["integral_2p"]
        )
    target_energy = calculate_ccsd_energy(
        real_targets_t1, real_targets_t2, batch["integral_2p"]
    )
    model_energy_error_batchwise = torch.abs(batch["e_corr_ccsd"] - model_energy)
    model_energy_error = model_energy_error_batchwise.mean()
    model_energy_percentage_error = torch.abs(
        model_energy_error_batchwise / batch["e_corr_ccsd"]
    ).mean()
    target_energy_error_batchwise = torch.abs(batch["e_corr_ccsd"] - target_energy)
    target_energy_error = target_energy_error_batchwise.mean()

    ## now calculate MP2 metrics
    mp2_mae_loss_elementwise = torch.nn.functional.l1_loss(
        batch["t2_mp2"], batch["t2_ccsd"], reduction="none"
    )
    mp2_mae_loss = mp2_mae_loss_elementwise.flatten(1).sum(dim=-1)
    mp2_real_error = (mp2_mae_loss / weight_t2).mean(-1)
    mp2_percentage_error = calculate_percentage_error(
        mp2_mae_loss_elementwise, batch["t2_ccsd"], weight_t2
    )

    mp2_energy_error_batchwise = torch.abs(batch["e_corr_ccsd"] - batch["e_corr_mp2"])
    mp2_energy_error = mp2_energy_error_batchwise.mean()
    mp2_energy_percentage_error = torch.abs(
        mp2_energy_error_batchwise / batch["e_corr_ccsd"]
    ).mean()

    return {
        "loss": loss.detach().clone(),
        "model_error_t1": model_error_t1.detach().clone(),
        "model_real_error_t1": model_real_error_t1.detach().clone(),
        "model_percentage_error_t1": model_percentage_error_t1.detach().clone(),
        "model_real_max_loss_t1": model_real_max_loss_t1.detach().clone(),
        "model_error_t2": model_error_t2.detach().clone(),
        "model_real_error_t2": model_real_error_t2.detach().clone(),
        "model_percentage_error_t2": model_percentage_error_t2.detach().clone(),
        "model_real_max_loss_t2": model_real_max_loss_t2.detach().clone(),
        "mp2_real_error": mp2_real_error.detach().clone(),
        "mp2_percentage_error": mp2_percentage_error.detach().clone(),
        "model_energy_error": model_energy_error.detach().clone(),
        "model_energy_percentage_error": model_energy_percentage_error.detach().clone(),
        "mp2_energy_error": mp2_energy_error.detach().clone(),
        "mp2_energy_percentage_error": mp2_energy_percentage_error.detach().clone(),
        "target_energy_error": target_energy_error.detach().clone(),
    }
