""" Point-based multi-layer perceptron. """

__all__ = ["PointMLP"]

from collections import OrderedDict
from typing import List, Optional, Type, Tuple

import torch
from torch import nn


class PointMLP(nn.Sequential):
    """
    Point-based multi-layer perceptron.

    Args:
        channels: The number input and output feature channels for each layer of the multi-layer perceptron. The length
            of :code:`channels` is equal to the number of layers + 1.
        activation_fn: Activation function that should be applied after each linear layer. Defaults to :code:`None`,
            which means that LeakyReLU with a negative slope of 0.2 is used.
        bias: Whether a bias should be used in the linear layers. Defaults to :code:`False`.
        norm_fn: Function that should be used for normalizing the values after each linear layer. Defaults to
            :code:`None`, which means that batch normalization is applied.
    """

    def __init__(
        self,
        channels: List[int],
        activation_fn: Optional[Type[torch.nn.Module]] = None,
        bias=False,
        norm_fn: Optional[Type[torch.nn.Module]] = None,
    ):
        if activation_fn is None:
            activation_layer: torch.nn.Module = nn.LeakyReLU(negative_slope=0.2)
        else:
            activation_layer = activation_fn()

        if norm_fn is None:
            norm_fn = torch.nn.BatchNorm1d

        modules: List[Tuple[str, nn.Module]] = []
        for i in range(len(channels) - 1):
            modules.append((f"linear_{i}", nn.Linear(channels[i], channels[i + 1], bias=bias)))
            modules.append((f"norm_{i}", norm_fn(channels[i + 1])))
            modules.append((f"relu_{i}", activation_layer))
        module_sequence = OrderedDict(modules)

        super().__init__(module_sequence)
