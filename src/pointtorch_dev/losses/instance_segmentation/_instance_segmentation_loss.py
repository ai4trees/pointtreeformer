""" Base class for implementing instance segmentation losses. """

__all__ = ["InstanceSegmentationLoss"]

from abc import ABC
from typing import Literal

import torch


class InstanceSegmentationLoss(torch.nn.Module, ABC):
    """
    Base class for implementing semantic segmentation losses.

    Args:
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed. Defaults to `"mean"`.
    """

    def __init__(self, reduction: Literal["mean", "sum", "none"] = "mean"):
        super().__init__()
        if reduction not in ["mean", "sum", "none"]:
            raise ValueError("Invalid reduction method.")
        self.reduction = reduction

    def _reduce_loss(self, loss: torch.Tensor) -> torch.Tensor:
        r"""
        Aggregates the loss values over the classes and samples of a batch.

        Args:
            loss: Loss to be aggregated.
        Returns:
            Aggregated loss value.

        Shape:
            - | :attr:`loss`: :math:`(N)` or :math:`(B)`
            - | Output: Same shape as input loss if :attr:`self.reduction` is `"none"`. Otherwise, scalar.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`B = \text{ batch size}`
        """

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
