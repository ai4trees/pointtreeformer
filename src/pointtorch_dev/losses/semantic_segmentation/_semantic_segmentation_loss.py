"""Base class for implementing semantic segmentation losses."""

__all__ = ["SemanticSegmentationLoss"]

from abc import ABC
from typing import Literal, Optional

import torch


class SemanticSegmentationLoss(torch.nn.Module, ABC):
    """
    Base class for implementing semantic segmentation losses.

    Args:
        apply_softmax: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the softmax function. Defaults to `True`.
        ignore_index: Specifies a target value that is ignored and does not contribute to the input gradient.
        label_smoothing: Amount of label smoothing. Label smoothing creates a probabilistic label tensor in which each
            class is given a uniform base probability, and the probability of the target class is reduced accordingly.
            Aiming to reduce overfitting, this technique was introduced in the paper `Cristian Szegedy, Vincent
            Vanhoucke, Sergey Ioffe, Jon Shlens, and Zbigniew Wojna. Rethinking the Inception Architecture for Computer
            Vision. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 2818 – 2826,
            2016. <https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Szegedy_Rethinking_the_Inception_
            CVPR_2016_paper.pdf>`_
            The label smoothing value must be a float between zero and one. Larger values mean that the label tensor is
            smoothed more strongly and becomes closer to a uniform distribution. A value of one means that the label
            tensor is transformed into a uniform distribution, which is usually not desirable.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed.

    Raises:
        ValueError: If :attr:`reduction` is set to a value other than `"none"`, `"mean"` or `"sum"`.

    Attributes:
        apply_softmax: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the softmax function.
        ignore_index: Target value that is ignored and does not contribute to the input gradient.
        label_smoothing: Amount of label smoothing.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes.
    """

    def __init__(
        self,
        apply_softmax: bool = True,
        ignore_index: Optional[int] = None,
        label_smoothing: float = 0.0,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        self.apply_softmax = apply_softmax
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        if reduction not in ["mean", "sum", "none"]:
            raise ValueError("Invalid reduction method.")
        self.reduction = reduction

    def one_hot_encode(self, target: torch.Tensor, num_classes: int) -> torch.Tensor:
        r"""
        Converts a label-encoded tensor to a one-hot-encoded tensor.

        Args:
            target: Label-encoded tensor that is to be converted to one-hot-encoding.
            num_classes: Number of unique classes in the dataset.
        Returns:
            One-hot-encoded tensor.

        Shape:
            - | :attr:`target`: :math:`(N, ...)`
            - | Output: :math:`(N, C, ...)`
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`C = \text{ number of classes}`
        """

        target_one_hot = torch.nn.functional.one_hot(target.long(), num_classes)  # pylint: disable=not-callable

        # torch.nn.functional.one_hot outputs a tensor of shape (N, ... , C).
        # This tensor is converted to a tensor of shape (N, C, ...)
        return target_one_hot.permute((0, target_one_hot.ndim - 1, *range(1, target_one_hot.ndim - 1)))

    def smooth_label(self, target: torch.Tensor, num_classes: int) -> torch.Tensor:
        r"""
        Smoothes a sharp, label-encoded label tensor and generates a probabilistic label tensor.

        Args:
            target: Label-encoded tensor to be smoothed. Each element of the tensor is expected to be a class index of
                integer type (label encoding).
            num_classes: Number of unique classes in the dataset.

        Returns:
            Smoothed target tensor.

        Shape:
            - | :attr:`target`: :math:`(N)`
            - | Output: :math:`(N, C)`
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`C = \text{ number of classes}`
        """
        if self.label_smoothing == 0:
            return self.one_hot_encode(target, num_classes).double()
        negative_probability = self.label_smoothing / num_classes
        positive_probability = (1 - self.label_smoothing) + negative_probability
        smoothed_label = torch.full(
            (len(target), num_classes),
            fill_value=negative_probability,
            device=target.device,
            dtype=torch.double,
        )
        smoothed_label = torch.scatter(smoothed_label, -1, target.unsqueeze(1), positive_probability)
        return smoothed_label

    def _reduce_loss(self, loss: torch.Tensor) -> torch.Tensor:
        r"""
        Aggregates the loss values over the classes and samples of a batch.

        Args:
            loss: Loss to be aggregated.
        Returns:
            Aggregated loss value. If :attr:`loss` is empty (e.g., because all targets of the batch are ignored), the
            mean and the sum are zero.

        Shape:
            - | :attr:`loss`: :math:`(N, C)`
            - | Output: :math:`(N, C)` if :attr:`self.reduction` is `"none"`. Otherwise, scalar.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`C = \text{ number of classes}`
        """

        if self.reduction == "mean":
            if loss.numel() == 0:
                # the mean of an empty tensor is NaN, while its sum is zero and still connected to the computation graph
                return loss.sum()
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
