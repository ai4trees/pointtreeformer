"""Base class for implementing instance detection metrics."""

__all__ = ["InstanceDetectionMetric"]

import abc
from typing import cast, Literal, Optional

import torch
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat

from pointtorch.metrics.instance_segmentation import match_instances
from pointtorch.operations.torch import make_labels_consecutive


class InstanceDetectionMetric(Metric, abc.ABC):
    """
    Base class for implementing instance detection metrics.

    Args:
        average: Defines when averaging is applied. Should be one of the following: :code:`"global"`: Accumulate
            instance counts over all reduce steps and compute the metric once when :code:`compute` is called |
            :code:`"per_reduce"`: Compute the metric in every reduce step and average those reduced metric values
            when :code:`compute` is called. Defaults to :code:`"global"`.
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
        unlabeled_instance_id: Instace ID that is assigned to unlabeled points that should not contribute to the metric
            computation. Defaults to :code:`None`.
        matching_method: Instance matching method to be used: :code:`"for_ai_net"` | :code:`"panoptic_segmentation"` |
            :code:`"tree_learn"`. For more details, see `pointtorch.metrics.instance_segmentation.match_instances \
            <https://ai4trees.github.io/pointtorch/main/pointtorch.metrics.instance_segmentation.html#pointtorch.\
metrics.instance_segmentation.match_instances>`__
        count_fp_if_matched_with_fn: Whether unmatched predicted instances should be counted as false positives even if
            they are the mutual best-IoU match of an unmatched (false negative) target instance. Defaults to
            :code:`True`.

    Raises:
        ValueError: If :code:`average` is set to an invalid value.
    """

    is_differentiable: Optional[bool] = None
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def __init__(
        self,
        *,
        average: Literal["global", "per_reduce"] = "global",
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        matching_method: Literal[
            "for_ai_net",
            "panoptic_segmentation",
            "tree_learn",
        ] = "panoptic_segmentation",
        count_fp_if_matched_with_fn: bool = True,
    ):
        super().__init__()
        if average not in {"global", "per_reduce"}:
            raise ValueError('Average must be one of: "global", "per_reduce".')

        self._average = average
        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._matching_method = matching_method
        self._count_fp_if_matched_with_fn = count_fp_if_matched_with_fn

        self.add_state("prediction", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")
        if self._average == "per_reduce":
            self.add_state("metric_values", default=[], dist_reduce_fx="cat")
        else:
            self.add_state("true_positives", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.add_state("false_positives", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.add_state("false_negatives", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(
        self, prediction: torch.Tensor, target: torch.Tensor, reduce: bool = False
    ):  # pylint: disable=arguments-differ
        r"""
        Updates the metric with additional predictions and targets.

        Args:
            prediction: Predicted instance IDs for each point.
            target: Ground truth instance IDs for each point.
            reduce: Whether the state of this metric can be reduced after the current update. If the :code:`update`
                method is called multiple times for different parts of the same point cloud and instances may be split
                across multiple point cloud parts, this should only be set to :code:`True` for the call of
                :code:`update` corresponding to the last point cloud part. If instances
                are not split across multiple calls of :code:`update` , this option can always be set to :code:`True`
                to avoid caching the predictions until :code:`compute` is called. Defaults to :code:`False`, which
                always produces correct results but may lead to increased memory usage due to caching of the
                predictions.

        Raises:
            ValueError: If the length of :code:`prediction` and :code:`target` do not match.

        Shape:
            - :attr:`prediction`: :math:`(N)`.
            - :attr:`target`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """

        if len(target) != len(prediction):
            raise ValueError("Target and prediction must have the same length.")

        if self._unlabeled_instance_id is not None:
            labeled_indices = torch.nonzero(target != self._unlabeled_instance_id, as_tuple=False).flatten()
            prediction = prediction[labeled_indices]
            target = target[labeled_indices]

        cast(list, self.prediction).append(prediction)
        cast(list, self.target).append(target)

        if reduce:
            self._reduce_metrics()

    def compute(self) -> torch.Tensor:
        """
        Computes and returns the metric value.
        """

        self._reduce_metrics()

        if self._average == "per_reduce":
            if len(cast(list, self.metric_values)) == 0:
                return torch.tensor(torch.nan, device=self.device)

            return dim_zero_cat(cast(list, self.metric_values)).nanmean()

        return self._compute(self.true_positives, self.false_positives, self.false_negatives)  # type: ignore[arg-type]  # pylint: disable=no-member

    def _reduce_metrics(self):
        if len(self.prediction) == 0:
            return

        prediction = dim_zero_cat(cast(list, self.prediction))
        target = dim_zero_cat(cast(list, self.target))

        cast(list, self.prediction).clear()
        cast(list, self.target).clear()

        prediction = cast(
            torch.Tensor,
            make_labels_consecutive(
                prediction, ignore_id=self._invalid_instance_id, start_id=self._invalid_instance_id + 1
            ),
        )
        target = cast(
            torch.Tensor,
            make_labels_consecutive(
                target, ignore_id=self._invalid_instance_id, start_id=self._invalid_instance_id + 1
            ),
        )

        matching_result = match_instances(
            target,
            prediction,
            invalid_instance_id=self._invalid_instance_id,
            method=self._matching_method,
            return_best_matches=not self._count_fp_if_matched_with_fn,
        )

        if self._count_fp_if_matched_with_fn:
            (
                matched_target_ids,
                matched_predicted_ids,
                _,
            ) = matching_result
        else:
            (
                matched_target_ids,
                matched_predicted_ids,
                _,
                best_target_ids_per_prediction,
                best_predicted_ids_per_target,
            ) = matching_result

        true_positives = (matched_target_ids != self._invalid_instance_id).sum()
        false_positives = (matched_target_ids == self._invalid_instance_id).sum()
        false_negatives = (matched_predicted_ids == self._invalid_instance_id).sum()

        if not self._count_fp_if_matched_with_fn:
            false_positives -= self._count_false_positives_matched_with_false_negatives(
                matched_target_ids,
                matched_predicted_ids,
                best_target_ids_per_prediction,  # pylint: disable=possibly-used-before-assignment
                best_predicted_ids_per_target,  # pylint: disable=possibly-used-before-assignment
            )

        if self._average == "per_reduce":
            cast(list, self.metric_values).append(self._compute(true_positives, false_positives, false_negatives))
        else:
            self.true_positives += true_positives  # pylint: disable=no-member
            self.false_positives += false_positives  # pylint: disable=no-member
            self.false_negatives += false_negatives  # pylint: disable=no-member

    def _count_false_positives_matched_with_false_negatives(
        self,
        matched_target_ids: torch.Tensor,
        matched_predicted_ids: torch.Tensor,
        best_target_ids_per_prediction: torch.Tensor,
        best_predicted_ids_per_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Counts unmatched (false positive) predictions that are mutual best matches of unmatched (false negative)
        targets according to the matching criterion.

        Args:
            matched_target_ids: Target instance ID matched to each predicted instance, or
                :attr:`_invalid_instance_id` for unmatched predicted instances.
            matched_predicted_ids: Predicted instance ID matched to each target instance, or
                :attr:`_invalid_instance_id` for unmatched target instances.
            best_target_ids_per_prediction: Best target instance ID for each predicted instance according to the
                matching criterion, including unmatched predicted instances. Predicted instances without any
                overlapping target are assigned :attr:`_invalid_instance_id`.
            best_predicted_ids_per_target: Best predicted instance ID for each target instance according to the
                matching criterion, including unmatched target instances. Target instances without any overlapping
                prediction are assigned :attr:`_invalid_instance_id`.

        Shape:
            - :code:`matched_target_ids`: :math:`(P)`
            - :code:`matched_predicted_ids`: :math:`(T)`
            - :code:`best_target_ids_per_prediction`: :math:`(P)`
            - :code:`best_predicted_ids_per_target`: :math:`(T)`

            | where
            |
            | :math:`P` = number of predicted instances
            | :math:`T` = number of target instances
        """

        false_negative_target_indices = torch.nonzero(
            matched_predicted_ids == self._invalid_instance_id, as_tuple=False
        ).flatten()

        if false_negative_target_indices.numel() == 0:
            return torch.tensor(0, device=matched_target_ids.device)

        best_predicted_ids_for_false_negatives = best_predicted_ids_per_target[false_negative_target_indices]
        has_best_prediction = best_predicted_ids_for_false_negatives != self._invalid_instance_id
        best_predicted_ids_for_false_negatives = best_predicted_ids_for_false_negatives[has_best_prediction]
        false_negative_target_indices = false_negative_target_indices[has_best_prediction]

        if best_predicted_ids_for_false_negatives.numel() == 0:
            return torch.tensor(0, device=matched_target_ids.device)

        start_instance_id = self._invalid_instance_id + 1
        best_predicted_indices = best_predicted_ids_for_false_negatives - start_instance_id
        best_target_indices = best_target_ids_per_prediction[best_predicted_indices] - start_instance_id

        is_false_positive = matched_target_ids[best_predicted_indices] == self._invalid_instance_id
        is_mutual_best_match = best_target_indices == false_negative_target_indices

        return (is_false_positive & is_mutual_best_match).sum()

    @abc.abstractmethod
    def _compute(
        self,
        true_positives: torch.Tensor,
        false_positives: torch.Tensor,
        false_negatives: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes and returns the metric.

        Args:
            true_positives: Number of true positive instances.
            false_positives: Number of false positive instances.
            false_negatives: Number of false negative instance.
        """
