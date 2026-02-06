"""Precision metric for multi-class semantic segmentation."""

__all__ = ["MultiClassPrecision"]

from typing import Optional, Literal, Any

from torchmetrics.classification import MulticlassPrecision as MulticlassPrecisionTorchMetrics

from ._multi_class_stat_scores import MultiClassStatScores


class MultiClassPrecision(MulticlassPrecisionTorchMetrics, MultiClassStatScores):
    r"""
    Computes the precision for multi-class semantic segmentation tasks.

    This class mirrors the implementation of :code:`torchmetrics.classification.MultiClassPrecision`, but replaces the
    custom bincount implementation (:code:`torchmetrics.utilities.data._bincount`) with a direct call to
    :code:`torch.bincount` for computing the confusion matrix.

    In deterministic mode, the :code:`torchmetrics` custom bincount switches to a deterministic implementation that has
    a significantly higher memory consumption. However, :code:`torch.bincount` is already deterministic in current
    versions of PyTorch when used without the :code:`weights` argument, making it a more memory-efficient alternative.

    Args:
        num_classes: Number of semantic classes.
        average: Defines the reduction that is applied over labels. Should be one of the following: :code:`micro`: Sum
            statistics over all labels | :code:`macro`: Calculate statistics for each label and average them |
            :code:`weighted`: Calculates statistics for each label and computes weighted average using their support |
            :code:`"none"` or :code:`None`: Calculates statistic for each label and applies no reduction.
        top_k: Number of highest probability or logit score predictions considered to find the correct label.
            Only works when :code:`preds` contain probabilities/logits.
        multidim_average: Defines how additionally dimensions :code:`...` should be handled. Should be one of the
            following: :code:`global`: Additional dimensions are flatted along the batch dimension. :code:`samplewise`:
            Statistic will be calculated independently for each sample on the :code:`N` axis. The statistics in this
            case are calculated over the additional dimensions.
        ignore_index: Specifies a target value that is ignored and does not contribute to the metric calculation
        validate_args: Whether input arguments and tensors should be validated for correctness. Set to :code:`False` for
            faster computations.
        zero_division: Should be `0` or `1`. The value returned when :math:`\text{TP} + \text{FP} = 0`.
        kwargs: Additional keyword arguments. See :code:`torchmetrics` documentation for supported metric keyword
            arguments.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        num_classes: Optional[int] = None,
        top_k: int = 1,
        average: Optional[Literal["micro", "macro", "weighted", "none"]] = "macro",
        multidim_average: Literal["global", "samplewise"] = "global",
        ignore_index: Optional[int] = None,
        validate_args: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            top_k=top_k,
            average=average,
            multidim_average=multidim_average,
            ignore_index=ignore_index,
            validate_args=validate_args,
            **kwargs,
        )
