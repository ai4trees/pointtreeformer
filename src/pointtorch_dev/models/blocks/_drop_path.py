"""Drop Path / Stochastic Depth module."""

__all__ = ["DropPath"]

import torch
from torch import nn


class DropPath(nn.Module):
    r"""
    Implementation of Drop Path, also known as Stochastic Depth. During model training it randomly deactivates some
    model layers by setting the corresponding feature vectors to zero. This requires a model design which allows to
    bypass the randomly deactivated model layers, e.g., through residual connections.

    Args:
        p: Probability of an element to be zeroed. Defaults to 0.
        scale_by_keep: Whether to scale the features by the keep probability. Defaults to :code:`True`.
    """

    def __init__(self, p: float = 0.0, scale_by_keep: bool = True) -> None:
        super().__init__()
        self.p = p
        self.keep_prob = 1 - p
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Forward pass of the DropPath layer.

        Args:
            x: Input tensor.

        Returns:
             Output tensor.

        Shape:
            - :code:`x`: :math:`(N, D)`
            - Output: :math:`(N, D)`

            | where
            |
            | :math:`N = \text{ Number of points}`
            | :math:`D = \text{ Number of feature channels}`
        """
        if self.p == 0 or not self.training:
            return x
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(self.keep_prob)
        if self.keep_prob > 0.0 and self.scale_by_keep:
            random_tensor = random_tensor / self.keep_prob
        return x * random_tensor

    def __repr__(self) -> str:
        """
        Returns:
            A string representation of the DropPath layer.
        """
        return f"drop_prob={round(self.p,3):0.3f}"
