"""Cross-entropy loss."""

__all__ = ["CrossEntropyLoss"]

from typing import cast, Literal, Optional

import torch

from ._semantic_segmentation_loss import SemanticSegmentationLoss


class CrossEntropyLoss(SemanticSegmentationLoss):
    r"""
    Wrapper for PyTorch's cross-entropy loss.

    Args:
        apply_softmax: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the softmax function. Defaults to `True`.
        clip_value: Maximum per-point loss value. Larger loss values are clipped to this value in order to prevent
            infinite values. Defaults to `100`.
        ignore_index: Specifies a target value that is ignored and does not contribute to the input gradient. Defaults
            to :code:`None`.
        label_smoothing: Amount of label smoothing. Label smoothing creates a probabilistic label tensor in which each
            class is given a uniform base probability, and the probability of the target class is reduced accordingly.
            Aiming to reduce overfitting, this technique was introduced in the paper `Cristian Szegedy, Vincent
            Vanhoucke, Sergey Ioffe, Jon Shlens, and Zbigniew Wojna. Rethinking the Inception Architecture for Computer
            Vision. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 2818 – 2826,
            2016. <https://doi.org/10.1109/CVPR.2016.308>`_ The label smoothing value must be a float between zero and
            one. Larger values mean that the label tensor is smoothed more strongly and becomes closer to a uniform
            distribution. A value of one means that the label tensor is transformed into a uniform distribution, which
            is usually not desirable.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed.
        weight: A rescaling weight given to each class. If given, has to be a tensor of shape :math:`(C)`, where
            :math:`C = \text{ number of classes}`.

    Raises:
        ValueError: If :attr:`reduction` is set to a value other than `"none"`, `"mean"` or `"sum"`.

    Attributes:
        apply_softmax: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the softmax function.
        clip_value: Maximum per-point loss value.
        ignore_index: Target value that is ignored and does not contribute to the input gradient.
        label_smoothing: Amount of label smoothing.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes.
        weight: Rescaling weight given to each class.
    """

    def __init__(
        self,
        *,
        apply_softmax: bool = True,
        clip_value: float = 100.0,
        ignore_index: Optional[int] = None,
        label_smoothing: float = 0.0,
        reduction: Literal["mean", "sum", "none"] = "mean",
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            apply_softmax=apply_softmax, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction=reduction
        )

        self.register_buffer("clip_value", torch.tensor(clip_value, dtype=torch.float), persistent=False)
        self.register_buffer("weight", weight, persistent=False)

        if self.apply_softmax:
            self._cross_entropy_loss = torch.nn.CrossEntropyLoss(
                reduction="none", weight=weight, label_smoothing=label_smoothing
            )

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, point_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""
        Computes the cross-entropy loss.

        Args:
            prediction: The prediction tensor. If :attr:`self.apply_softmax` is `True`, each element is expected to be a
                raw logit value. Otherwise, each element is expected to be a class probability.
            target: The target tensor, where each element is a class index of integer type (label encoding).
            point_weight: Rescaling weight given to each point. Defaults to `None`, which means that the point-wise
                losses are not rescaled.
        Returns:
            Loss value.

        Shape:
            - | :attr:`prediction`: :math:`(N, C)`
            - | :attr:`target`: :math:`(N)`
            - | :attr:`point_weight`: :math:`(N)`
            - | Output: :math:`(N)` if :attr:`self.reduction` is `"none"`. Otherwise, scalar.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`C = \text{ number of classes}`
        """

        if self.ignore_index is not None:
            keep_mask = target != self.ignore_index
            if point_weight is not None:
                point_weight = point_weight[keep_mask]
            target = target[keep_mask]
            prediction = prediction[keep_mask]

        if self.apply_softmax:
            cross_entropy_loss = self._cross_entropy_loss(prediction, target)
        else:
            target = self.smooth_label(target, prediction.size(-1))
            cross_entropy_loss = torch.minimum(-target * torch.log(prediction), cast(torch.Tensor, self.clip_value))
            cross_entropy_loss[target == 0] = 0
            if self.weight is not None:
                cross_entropy_loss *= cast(torch.Tensor, self.weight)
            cross_entropy_loss = cross_entropy_loss.sum(dim=-1)

        if point_weight is not None:
            cross_entropy_loss = point_weight * cross_entropy_loss

        return self._reduce_loss(cross_entropy_loss)
