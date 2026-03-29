from functools import partial
from typing import Dict, List, Set, Tuple

from torch import Tensor
from torch.nn import Module
from torch.utils.hooks import RemovableHandle


def output_and_intermediates(
    model: Module, x: Tensor, names: Set[str]
) -> Dict[str, Tensor]:
    """Feed data through the net, store specified in/outputs.

    Args:
        x: The input to the first layer.
        model: The model whose in/outputs are stored.
        names: Names of layers whose in/outputs are stored.

    Returns:
        A dictionary with the stored in/outputs. Each key is
        the layer name prefixed by either 'in' or 'out'.
    """
    intermediates = {}

    # install hooks on modules whose in/outputs are stored
    handles: List[RemovableHandle] = []

    for name in names:
        hook = partial(store_io, name=name, destination=intermediates)
        layer = model.get_submodule(name)
        handles.append(layer.register_forward_hook(hook))

    output = model(x)

    # remove hooks
    for handle in handles:
        handle.remove()

    return output, intermediates


def store_io(
    module: Module,
    inputs: Tuple[Tensor],
    output: Tensor,
    name: str,
    destination: Dict[str, Tensor],
):
    """Store the in/output of a module in a dictionary.

    This function can be partially evaluated and then used
    as forward hook.

    Args:
        module: The layer whose in/output is stored.
        inputs: The inputs to the layer.
        output: The output of the layer.
        name: The name under which in/outputs are stored.
            Inputs/Outputs are suffixed with '_in/_out'.
        destination: Dictionary where in/outputs are stored.
    """

    if isinstance(inputs[0], dict):
        input_copy = {
            k: v.detach().clone() if isinstance(v, Tensor) else v
            for k, v in inputs[0].items()
        }
        output_copy = {
            k: v.detach().clone() if isinstance(v, Tensor) else v
            for k, v in output.items()
        }

        destination[f"{name}_in"] = input_copy
        destination[f"{name}_out"] = output_copy
    else:
        destination[f"{name}_in"] = inputs[0]
        destination[f"{name}_out"] = output
