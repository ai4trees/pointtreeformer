""" Abstract base class for implementing semantic segmentation losses. """

__all__ = ["OffsetL2Loss"]

from typing import Literal, Optional

import torch


class OffsetL2Loss(torch.nn.Module):
    """
    L2 offset loss function as used in `Henrich, Jonathan, et al. "TreeLearn: A Comprehensive Deep Learning Method for \
    Segmenting Individual Trees from Forest Point Clouds." arXiv preprint arXiv:2309.08471 (2023). \
    <https://arxiv.org/abs/2309.08471>`_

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

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""
        Computes the L2 offset loss.

        Args:
            prediction: The prediction tensor.
            target: The target tensor.
            mask: Boolean mask indicating which points to include in the loss computation.

        Returns:
            Loss value.

        Shape:
            - :attr:`prediction`: :math:`(N, 3)`
            - :attr:`target`: :math:`(N, 3)`
            - :attr:`mask`: :math:`(N)`
            - Output: :math:`(N)` if :attr:`self.reduction` is `"none"`. Otherwise, scalar.

              | where
              |
              | :math:`N = \text{ number of points}`
        """
        if mask is not None:
            prediction = prediction[mask]
            target = target[mask]

        l2_norms = torch.linalg.norm(prediction - target, dim=-1)  # pylint: disable=not-callable

        if self.reduction == "none":
            return l2_norms
        if self.reduction == "sum":
            return l2_norms.sum()
        return l2_norms.mean()
