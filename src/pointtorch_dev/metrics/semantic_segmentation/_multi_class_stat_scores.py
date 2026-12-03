"""Stat scores for multi-class semantic segmentation."""

__all__ = ["MultiClassStatScores"]

from typing import Optional, Literal, Any

from torchmetrics.classification import MulticlassStatScores as MulticlassStatScoresTorchMetrics
from torchmetrics.utilities.data import select_topk
from torchmetrics.functional.classification.stat_scores import (
    _multiclass_stat_scores_tensor_validation,
    _multiclass_stat_scores_format,
    _refine_preds_oh,
)
import torch
from torch import Tensor


def _multiclass_stat_scores_update(  # pylint: disable=too-many-positional-arguments, disable=too-many-locals, disable=too-many-statements
    preds: Tensor,
    target: Tensor,
    num_classes: int,
    top_k: int = 1,
    average: Optional[Literal["micro", "macro", "weighted", "none"]] = "macro",
    multidim_average: Literal["global", "samplewise"] = "global",
    ignore_index: Optional[int] = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Computes the number of true positives, false positives, true negatives, and false negatives between :code:`pred` and
    :code:`target`.

    - If :code:`multidim_average`` is equal to :code:`samplewise` or :code:`top_k` is not 1, we transform both
      :code:`preds` and :code:`target` into one-hot format.
    - Else we calculate statistics by first calculating the confusion matrix and afterwards deriving the
      statistics from that
    - Remove all datapoints that should be ignored. Depending on if :code:`ignore_index` is in the set of labels
      or outside we have do use different augmentation strategies when one-hot encoding.

    Args:
        :code:`preds`: Predicted semantic class IDs or probabilities/logits.
        :code:`target`: Target semantic class IDs.
        num_classes: Number of semantic classes.
        average: Defines the reduction that is applied over labels. Should be one of the following: :code:`"micro"`: Sum
            statistics over all labels | :code:`"macro"`: Calculate statistics for each label and average them |
            :code:`"weighted"`: Calculates statistics for each label and computes weighted average using their support |
            :code:`"none"` or :code:`None`: Calculates statistic for each label and applies no reduction
        top_k: Number of highest probability or logit score predictions considered to find the correct label.
            Only works when :code:`preds` contain probabilities/logits.
        multidim_average: Defines how additionally dimensions :code:`...` should be handled. Should be one of the
            following: :code:`"global"`: Additional dimensions are flatted along the batch dimension |
            :code:`"samplewise"`: Statistic will be calculated independently for each sample on the :code:`N` axis.
            The statistics in this case are calculated over the additional dimensions.
        ignore_index: Specifies a target value that is ignored and does not contribute to the metric calculation.

    Returns: Tuple of four scalar tensors representing the number of true positives, false positives, true negatives,
    and false negatives, respectively.

    Shape:
    - :attr:`preds`: :math:`(N, C, ...)` if :code:`top_k` is > 1 else :math:`(N, ...)`
    - :attr:`target`: :math:`(N, ...)`
    - :attr:`Output`: Tuple of four tensors, all with the following shape:
        - :math:`(N, C)` if :code:`multidim_average` is :code:`"samplewise"`
        - :math:`(1)` :code:`multidim_average` is :code:`"global"` and :code:`average` is :code:`"micro"`
        - :math:`(C)` otherwise

    | where
    |
    | :math:`B` = batch size
    | :math:`C` = number of semantic classes
    | :math:`N` = number of points
    """
    if multidim_average == "samplewise" or top_k != 1:
        ignore_in = 0 <= ignore_index <= num_classes - 1 if ignore_index is not None else None
        if ignore_index is not None and not ignore_in:
            preds = preds.clone()
            target = target.clone()
            idx = target == ignore_index
            target[idx] = num_classes
            idx = idx.unsqueeze(1).repeat(1, num_classes, 1) if preds.ndim > target.ndim else idx
            preds[idx] = num_classes

        if top_k > 1:
            preds_oh = torch.movedim(select_topk(preds, topk=top_k, dim=1), 1, -1)
            preds_oh = _refine_preds_oh(preds, preds_oh, target, top_k)
        else:
            preds_oh = torch.nn.functional.one_hot(  # pylint: disable=not-callable
                preds.long(), num_classes + 1 if ignore_index is not None and not ignore_in else num_classes
            )

        target_oh = torch.nn.functional.one_hot(  # pylint: disable=not-callable
            target.long(), num_classes + 1 if ignore_index is not None and not ignore_in else num_classes
        )

        if ignore_index is not None:
            if 0 <= ignore_index <= num_classes - 1:
                target_oh[target == ignore_index, :] = -1
            else:
                preds_oh = preds_oh[..., :-1] if top_k == 1 else preds_oh
                target_oh = target_oh[..., :-1]
                target_oh[target == num_classes, :] = -1
        sum_dim = [0, 1] if multidim_average == "global" else [1]
        tp = ((target_oh == preds_oh) & (target_oh == 1)).sum(sum_dim)
        fn = ((target_oh != preds_oh) & (target_oh == 1)).sum(sum_dim)
        fp = ((target_oh != preds_oh) & (target_oh == 0)).sum(sum_dim)
        tn = ((target_oh == preds_oh) & (target_oh == 0)).sum(sum_dim)
    elif average == "micro":
        preds = preds.flatten()
        target = target.flatten()
        if ignore_index is not None:
            idx = target != ignore_index
            preds = preds[idx]
            target = target[idx]
        tp = (preds == target).sum()
        fp = (preds != target).sum()
        fn = (preds != target).sum()
        tn = num_classes * preds.numel() - (fp + fn + tp)
    else:
        preds = preds.flatten()
        target = target.flatten()
        if ignore_index is not None:
            idx = target != ignore_index
            preds = preds[idx]
            target = target[idx]
        unique_mapping = target.to(torch.long) * num_classes + preds.to(torch.long)
        bins = torch.bincount(unique_mapping, minlength=num_classes**2)
        confmat = bins.reshape(num_classes, num_classes)
        tp = confmat.diag()
        fp = confmat.sum(0) - tp
        fn = confmat.sum(1) - tp
        tn = confmat.sum() - (fp + fn + tp)

    return tp, fp, tn, fn


class MultiClassStatScores(MulticlassStatScoresTorchMetrics):  # pylint: disable=abstract-method
    r"""
    Computes true positives, false positives, true negatives, false negatives and the support for multiclass tasks.

    This class mirrors the implementation of :code:`torchmetrics.classification.MultiClassStatScores`, but replaces the
    custom bincount implementation (:code:`torchmetrics.utilities.data._bincount`) with a direct call to
    :code:`torch.bincount` for computing the confusion matrix. In deterministic mode, the :code:`torchmetrics` custom
    bincount switches to a deterministic implementation that has a significantly higher memory consumption. However,
    :code:`torch.bincount` is already deterministic in current versions of PyTorch when used without the :code:`weights`
    argument, making it a more memory-efficient alternative.

    Args:
        num_classes: Number of semantic classes.
        average: Defines the reduction that is applied over labels. Should be one of the following: :code:`"micro"`: Sum
            statistics over all labels | :code:`"macro"`: Calculate statistics for each label and average them |
            :code:`"weighted"`: Calculates statistics for each label and computes weighted average using their support |
            :code:`"none"` or :code:`None`: Calculates statistic for each label and applies no reduction
        top_k: Number of highest probability or logit score predictions considered to find the correct label.
            Only works when :code:`preds` contain probabilities/logits.
        multidim_average: Defines how additionally dimensions :code:`...` should be handled. Should be one of the
            following: :code:`"global"`: Additional dimensions are flatted along the batch dimension |
            :code:`"samplewise"`: Statistic will be calculated independently for each sample on the :code:`N` axis.
            The statistics in this case are calculated over the additional dimensions.
        ignore_index: Specifies a target value that is ignored and does not contribute to the metric calculation.
        validate_args: Whether input arguments and tensors should be validated for correctness. Set to :code:`False` for
            faster computations.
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
            _multiclass_stat_scores_tensor_validation(
                preds, target, self.num_classes, self.multidim_average, self.ignore_index
            )
        preds, target = _multiclass_stat_scores_format(preds, target, self.top_k)
        num_classes = self.num_classes if self.num_classes is not None else 1
        tp, fp, tn, fn = _multiclass_stat_scores_update(
            preds, target, num_classes, self.top_k, self.average, self.multidim_average, self.ignore_index
        )
        self._update_state(tp, fp, tn, fn)
