import torch


def calculate_percentage_error(
    loss_elementwise, target, weight, cutoff=1e-6, epsilon=1e-14
):
    """
    weight means the number of real values in tensor (don't count the padding 0)
    """
    # mask = torch.abs(target) < cutoff
    # real_mae_loss_elementwise_filtered = mask * loss_elementwise * torch.heaviside(loss_elementwise - 1e-6, torch.zeros_like(loss_elementwise)) + (1 - mask.to(torch.int)) * loss_elementwise
    # percentage_error_value = (real_mae_loss_elementwise_filtered / (torch.abs(target) + epsilon)).mean()
    mask = torch.abs(target) > cutoff
    real_mae_loss_elementwise_filtered = mask * loss_elementwise
    percentage_error_value_elementwise = real_mae_loss_elementwise_filtered / (
        torch.abs(target) + epsilon
    )
    percentage_error_value_batchwise = percentage_error_value_elementwise.flatten(
        1
    ).sum(dim=-1)
    # sum up the tensor, excluding the batch dimension, (batch, oc, oc, vi, vi) -> (batch), or (batch, oc, vi) -> (batch). and then mean.
    percentage_error_value = (percentage_error_value_batchwise / weight).mean()
    return percentage_error_value



def ccsd_energy_integral_weighted_loss(loss_function, prediction, target, integral_2p, num_amplitudes, contraction="sum", mode='additive',  integral_weight=1.0, **kwargs):
    weight = integral_2p.permute((0, 1, 3, 2, 4))  # in physicist notation <ij|ab>
    weight = 2 * weight - weight.permute((0, 1, 2, 4, 3))
    weight = torch.abs(weight)
    
    if mode == 'tradeoff':
        weight = weight / weight.sum(dim=(-1, -2, -3, -4)) * num_amplitudes
        weight = weight * integral_weight + (1 - integral_weight)
    
    if mode == 'additive':
        weight = weight / weight.max()
        weight = 1 + weight * integral_weight 

    if contraction == "sum":
        return (
            ((loss_function(prediction, target, reduction="none") * weight).flatten(1).sum(dim=-1)).mean(-1)
        )
    elif contraction == "mean":
        return (
            ((loss_function(prediction, target, reduction="none") * weight).flatten(1).sum(dim=-1) / num_amplitudes).mean(-1)
        )
    


def calculate_default_loss(loss_function, output, target, num_amplitudes, contraction="sum", **kwargs):
    if contraction == "sum":
        loss_value = (
            loss_function(output, target, reduction="none").flatten(1).sum(dim=-1).mean(-1)
        )
    elif contraction == "mean":
        loss_value = (
            (loss_function(output, target, reduction="none").flatten(1).sum(dim=-1) / num_amplitudes).mean(-1)
        )
    
    return loss_value


def calculate_weighted_loss(loss_function, output, target, num_amplitudes, contraction="sum", **kwargs):
    weighted_sum_square = torch.sum(target**2, dim=(-1, -2, -3, -4)) / num_amplitudes
    loss_value = (
        loss_function(output, target, reduction="none").sum(dim=(-1, -2, -3, -4))
        / weighted_sum_square
    ).mean(-1)
    return loss_value
    

def initialize_loss_function(config):
    loss_fn_name = config.trainer.loss_function
    loss_function_ = getattr(torch.nn.functional, loss_fn_name, None)
    if loss_function_ is None:
        raise ValueError(
            f"Loss function '{loss_fn_name}' not found in torch.nn.functional"
        )

    loss_function_t1 = lambda output, target, **kwargs: calculate_default_loss(loss_function_, output, target, contraction=config.trainer.loss_contraction, **kwargs)
    
    """Set the appropriate loss function based on config."""
    if config.trainer.loss_type == "default":
        loss_function_t2 = lambda output, target, **kwargs: calculate_default_loss(loss_function_, output, target, contraction=config.trainer.loss_contraction, **kwargs)
    elif config.trainer.loss_type == "weighted":
        loss_function_t2 = lambda output, target, weight, **kwargs: calculate_weighted_loss(loss_function_, output, target, weight, contraction=config.trainer.loss_contraction, **kwargs)
    elif config.trainer.loss_type == "integral_weighted":
        loss_function_t2 = lambda output, target, integral_2p, **kwargs: ccsd_energy_integral_weighted_loss(loss_function_, output, target, integral_2p, contraction=config.trainer.loss_contraction, mode=config.trainer.integral_weight_mode, integral_weight=config.trainer.integral_weight, **kwargs)

    return loss_function_t1, loss_function_t2