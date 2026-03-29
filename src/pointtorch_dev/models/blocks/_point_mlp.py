"""Point-based multi-layer perceptron."""

__all__ = ["PointMLP"]

from collections import OrderedDict
from typing import List, Literal, Optional, Type, Tuple

import torch
from torch import nn


class PointMLP(torch.nn.Module):
    """
    Point-based multi-layer perceptron.

    Args:
        channels: The number input and output feature channels for each layer of the multi-layer perceptron. The length
            of :code:`channels` is equal to the number of layers + 1.
        activation_fn: Activation function that should be applied after each linear layer. Defaults to :code:`None`,
            which means that LeakyReLU with a negative slope of 0.2 is used.
        bias: Whether a learnable bias should be used in the linear layers. If :code:`norm_fn` is a batch normalization
            layer, it is recommended to set this to :code:`False`, since the batch normalization will cancel out the
            bias anyways. Defaults to :code:`False`.
        norm_fn: Function that should be used for normalizing the values after each linear layer. Defaults to
            :code:`None`, which means that no normalization is applied.
        last_layer_with_activation: Whether the last layer of the multi-layer perceptron should be followed by
            normalization and activation layers. Defaults to :code:`True`.
        last_layer_bias: Whether a learnable bias should be used in the last layer of the multi-layer perceptron.
            Defaults to :code:`False`.
        p_dropout: Probability to apply dropout after each layer. Defaults to :math:`0`, which means that no dropout is
            applied.
    """

    def __init__(
        self,
        channels: List[int],
        *,
        activation_fn: Optional[Type[torch.nn.Module]] = None,
        bias: bool = False,
        norm_fn: Optional[Type[torch.nn.Module]] = None,
        last_layer_with_activation: bool = True,
        last_layer_bias: bool = False,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        if activation_fn is None:
            activation_layer: torch.nn.Module = nn.LeakyReLU(negative_slope=0.1)
        else:
            activation_layer = activation_fn()

        modules: List[Tuple[str, nn.Module]] = []
        if last_layer_with_activation:
            num_layers_with_activation = len(channels) - 1
        else:
            num_layers_with_activation = len(channels) - 2
        for i in range(num_layers_with_activation):
            use_bias = last_layer_bias if i == len(channels) - 2 else bias
            modules.append((f"linear_{i}", nn.Linear(channels[i], channels[i + 1], bias=use_bias)))
            if norm_fn is not None:
                modules.append((f"norm_{i}", norm_fn(channels[i + 1])))
            modules.append((f"activation_{i}", activation_layer))
            if p_dropout > 0:
                modules.append((f"dropout_{i}", nn.Dropout(p_dropout)))
        if not last_layer_with_activation:
            modules.append(
                (f"linear_{num_layers_with_activation}", nn.Linear(channels[-2], channels[-1], bias=last_layer_bias))
            )
        module_sequence = OrderedDict(modules)

        self.layers = nn.Sequential(module_sequence)

        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Forward method of the PointMLP module.

        Args:
            x: Input features.

        Returns:
            Transformed features.

        Shape:
            - :code:`x`: :math:`(N, D)`
            - Output: :math:`(N, D')`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`D' = \text{ number of output feature channels}`
        """

        return self.layers(x)

    def _init_weights(self) -> None:
        """
        Initalizes weights and biases to pre-determined values for itself and its sub modules.
        """

        gain = 1.0
        nonlinearity: Optional[Literal["leaky_relu", "relu"]] = None
        for module in self.modules():
            if isinstance(module, nn.LeakyReLU):
                gain = nn.init.calculate_gain("leaky_relu", module.negative_slope)
                nonlinearity = "leaky_relu"
                break
            if isinstance(module, nn.ReLU):
                gain = nn.init.calculate_gain("relu")
                nonlinearity = "relu"
                break

        if nonlinearity is not None:
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_uniform_(module.weight, a=gain, nonlinearity=nonlinearity)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
        else:
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
