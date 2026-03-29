import torch


def normalize_tensor_list(tensor_list, cutoff=None, drift=True, update_tensor=True):
    """
    Normalize a list of tensors based on global mean and standard deviation.
    This approach reduces memory consumption by normalizing tensors in place.

    Parameters:
    - tensor_list: List of tensors to be normalized.
    - cutoff: Optional float value to filter out terms when calculating variance.
              Default is None, meaning no filtering.

    Returns:
    - List of normalized tensors (modified in place), global mean, and global std.
    """

    # Step 1: Calculate global mean (streaming approach)
    total_sum = 0
    total_count = 0
    for tensor in tensor_list:
        total_sum += tensor.sum()
        total_count += tensor.numel()

    mean_val = total_sum / total_count if drift else 0

    # Step 2: Calculate variance (streaming approach)
    variance_sum = 0
    filtered_count = 0
    for tensor in tensor_list:
        variance_sum += ((tensor - mean_val) ** 2).sum()
        filtered_count += tensor.numel()

    variance = variance_sum / filtered_count
    std_val = torch.sqrt(variance)

    if update_tensor:
        # Step 3: In-place normalization of each tensor in the list
        for tensor in tensor_list:
            tensor.sub_(mean_val).div_(std_val)  # In-place subtraction and division

    return tensor_list, mean_val, std_val


def decnormalize_tensor(y2):
    y2 = torch.where(
        y2 == -0.0, torch.tensor(0.0, dtype=y2.dtype, device=y2.device), y2
    )
    sign = torch.sign(y2)
    y3 = sign * torch.pow(10, 1 / ((-sign) * y2))
    return y3


def zero_filter(tensor_list, cutoff=1e-8):
    tensor_mask_list = []
    for tensor in tensor_list:
        tensor = torch.where(
            torch.abs(tensor) < cutoff, torch.tensor(0.0, device=tensor.device), tensor
        )
        tensor_mask_list.append(tensor)
    return tensor_mask_list


def norm(tensor, mean, std):
    return (tensor - mean) / std


def denorm(tensor, mean, std):
    return (tensor * std) + mean



def compute_basic_stats(tensor):
    """
    Computes basic statistics (mean, variance, max-min range, Laplacian variance) for a tensor.

    Parameters:
    - tensor (torch.Tensor): The input tensor.

    Returns:
    - tuple: (mean, variance, max_min, lap_var)
    """
    mean = torch.mean(tensor)
    var = torch.var(tensor)
    max_min = 0.5 * (torch.max(tensor) - torch.min(tensor))
    lap_var = torch.median(torch.abs(tensor - mean)) / torch.log(torch.tensor(2.0))

    return mean, var, max_min, lap_var


def compute_basic_stats_list(tensor_list):
    """
    Computes basic statistics in a memory-efficient way, avoiding large tensor concatenation.
    """
    sum_vals, sum_sq_vals = 0, 0
    max_val, min_val = float("-inf"), float("inf")
    n_elements = 0
    lap_var_list = []

    for t in tensor_list:
        t_flat = t.flatten()
        sum_vals += t_flat.sum()
        sum_sq_vals += (t_flat**2).sum()
        max_val = max(max_val, t_flat.max().item())
        min_val = min(min_val, t_flat.min().item())
        lap_var_list.append(torch.abs(t_flat - t_flat.mean()).median())

        n_elements += t_flat.numel()

    mean = sum_vals / n_elements
    var = (sum_sq_vals / n_elements) - (mean**2)
    max_min = 0.5 * (max_val - min_val)
    lap_var = torch.median(torch.stack(lap_var_list)) / torch.log(torch.tensor(2.0))

    return mean, var, max_min, lap_var
