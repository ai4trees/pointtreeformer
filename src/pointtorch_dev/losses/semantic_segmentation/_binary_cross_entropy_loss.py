"""Binary cross-entropy loss."""

__all__ = ["BinaryCrossEntropyLoss"]

from typing import Literal, Optional

import torch
import torch.nn.functional as F

from ._semantic_segmentation_loss import SemanticSegmentationLoss


class BinaryCrossEntropyLoss(SemanticSegmentationLoss):
    r"""
    Wrapper for PyTorch's binary cross-entropy loss.

    Args:
        apply_sigmoid: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the sigmoid function. Defaults to `True`.
        ignore_index: Specifies a target value that is ignored and does not contribute to the input gradient. Defaults
            to :code:`None`.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed.

    Raises:
        ValueError: If :attr:`reduction` is set to a value other than `"none"`, `"mean"` or `"sum"`.

    Attributes:
        apply_sigmoid: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the sigmoid function.
        ignore_index: Target value that is ignored and does not contribute to the input gradient.
        reduction: Reduction to aggregate the loss values.
    """

    def __init__(
        self,
        *,
        apply_sigmoid: bool = True,
        ignore_index: Optional[int] = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ):
        super().__init__(ignore_index=ignore_index, reduction=reduction)

        self.apply_sigmoid = apply_sigmoid

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, point_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""
        Computes the binary cross-entropy loss.

        Args:
            prediction: The prediction tensor. If :attr:`apply_sigmoid` is `True`, each element is expected to be a
                raw logit value. Otherwise, each element is expected to be a class probability.
            target: The binary target tensor. It must have the same shape as :attr:`prediction`, where each non-ignored
                element is expected to be either `0` or `1`.
            point_weight: Rescaling weight given to each point. Defaults to `None`, which means that the point-wise
                losses are not rescaled.
        Returns:
            Loss value.

        Shape:
            - | :attr:`prediction`: :math:`(N)`
            - | :attr:`target`: :math:`(N)`
            - | :attr:`point_weight`: :math:`(N)`
            - | Output: Non-ignored loss values if :attr:`self.reduction` is `"none"`. Otherwise, scalar.
              |
              | where
              |
              | :math:`N` = number of points
        """

        keep_mask = target != self.ignore_index if self.ignore_index is not None else None
        if keep_mask is not None:
            target = target.masked_fill(~keep_mask, 0)
        target = target.to(dtype=prediction.dtype)

        loss = (
            F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
            if self.apply_sigmoid
            else F.binary_cross_entropy(prediction, target, reduction="none")
        )

        if point_weight is not None:
            loss = loss * point_weight

        if keep_mask is not None:
            loss = loss[keep_mask]
            if loss.numel() == 0 and self.reduction != "none":
                return prediction.new_zeros(())

        return self._reduce_loss(loss)
