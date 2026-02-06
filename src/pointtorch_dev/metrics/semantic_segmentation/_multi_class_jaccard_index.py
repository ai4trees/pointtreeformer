"""Jaccard index (IoU) for multi-class semantic segmentation."""

__all__ = ["MultiClassJaccardIndex"]

from typing import Optional, Literal, Any

from torchmetrics.classification import MulticlassJaccardIndex as MulticlassJaccardIndexTorchMetrics
from torchmetrics.functional.classification.confusion_matrix import (
    _multiclass_confusion_matrix_format,
    _multiclass_confusion_matrix_tensor_validation,
)
import torch
from torch import Tensor


def _multiclass_confusion_matrix_update(preds: Tensor, target: Tensor, num_classes: int) -> Tensor:
    """
    Computes confusion matrix between prediction and target.

    Args:
        preds: Predicted semantic class IDs.
        target: Target semantic class IDs.
        num_classes: Number of semantic classes.

    Returns:
        Confusion matrix between :code:`preds` and :code:`target`.

    Shape:
        - :attr:`preds`: :math:`(N)`.
        - :attr:`target`: :math:`(N)`
        - Output: :math:`(C, C)`

        | where
        |
        | :math:`C` = number of semantic classes
        | :math:`N` = number of points
    """
    unique_mapping = target.to(torch.long) * num_classes + preds.to(torch.long)
    bins = torch.bincount(unique_mapping, minlength=num_classes**2)

    return bins.reshape(num_classes, num_classes)


class MultiClassJaccardIndex(MulticlassJaccardIndexTorchMetrics):
    r"""
    Calculates the Jaccard Index, also known as Intersection over Union (IoU), for multi-class semantic segmentation
    tasks.

    This class mirrors the implementation of :code:`torchmetrics.classification.MulticlassJaccardIndex`, but replaces
    the custom bincount implementation (:code:`torchmetrics.utilities.data._bincount`) with a direct call to
    :code:`torch.bincount` for computing the confusion matrix.

    In deterministic mode, the :code:`torchmetrics` custom bincount implementation switches to a deterministic algorithm
    that has a significantly higher memory consumption. However, :code:`torch.bincount` is already deterministic in
    current versions of PyTorch when used without the :code:`weights` argument, making it a more memory-efficient
    alternative.

    Args:
        num_classes: Number of semantic classes.
        average: Defines the reduction that is applied over labels. Should be one of the following: :code:`micro`: Sum
            statistics over all labels | :code:`macro`: Calculate statistics for each label and average them |
            :code:`weighted`: Calculates statistics for each label and computes weighted average using their support |
            :code:`"none"` or :code:`None`: Calculates statistic for each label and applies no reduction.
        ignore_index: Specifies a target value that is ignored and does not contribute to the metric calculation.
        validate_args: Whether input arguments and tensors should be validated for correctness. Set to :code:`False` for
            faster computations.
        zero_division: Value to replace when there is a division by zero. Should be `0` or `1`.
        kwargs: Additional keyword arguments. See :code:`torchmetrics` documentation for supported metric keyword
            arguments.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        num_classes: int,
        average: Optional[Literal["micro", "macro", "weighted", "none"]] = "macro",
        ignore_index: Optional[int] = None,
        validate_args: bool = True,
        zero_division: float = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            average=average,
            ignore_index=ignore_index,
            validate_args=validate_args,
            zero_division=zero_division,
            **kwargs,
        )

    def update(self, preds: Tensor, target: Tensor) -> None:
        """
        Update state with predictions and targets.

        Args:
            preds: Predicted semantic class IDs or probabilities/logits..
            target: Target semantic class IDs.

        Shape:
            - :attr:`preds`: :math:`(N, ...)` or :code:`(N, C, ...)`.
            - :attr:`target`: :math:`(N, ...)`

            | where
            |
            | :math:`C` = number of semantic classes
            | :math:`N` = number of data points or batch items
        """

        if self.validate_args:
            _multiclass_confusion_matrix_tensor_validation(preds, target, self.num_classes, self.ignore_index)

        preds, target = _multiclass_confusion_matrix_format(preds, target, self.ignore_index)
        confmat = _multiclass_confusion_matrix_update(preds, target, self.num_classes)
        self.confmat += confmat  # pylint: disable=no-member
