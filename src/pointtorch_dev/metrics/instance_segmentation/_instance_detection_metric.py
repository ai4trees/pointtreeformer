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
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
        unlabeled_instance_id: Instace ID that is assigned to unlabeled points that should not contribute to the metric
            computation. Defaults to :code:`None`.
        matching_method: Instance matching method to be used: :code:`"for_ai_net"` | :code:`"panoptic_segmentation"` |
            :code:`"tree_learn"`. For more details, see `pointtorch.metrics.instance_segmentation.match_instances \
            <https://ai4trees.github.io/pointtorch/main/pointtorch.metrics.instance_segmentation.html#pointtorch.\
metrics.instance_segmentation.match_instances>`__
    """

    is_differentiable: Optional[bool] = None
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def __init__(
        self,
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        matching_method: Literal[
            "for_ai_net",
            "panoptic_segmentation",
            "tree_learn",
        ] = "panoptic_segmentation",
    ):
        super().__init__()
        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._matching_method = matching_method

        self.add_state("prediction", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")
        self.true_positives = torch.tensor(0.0)
        self.false_positives = torch.tensor(0.0)
        self.false_negatives = torch.tensor(0.0)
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

        return self._compute(self.true_positives, self.false_positives, self.false_negatives)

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

        matched_target_ids, matched_predicted_ids, _ = match_instances(
            target, prediction, invalid_instance_id=self._invalid_instance_id, method=self._matching_method
        )

        self.true_positives += (matched_target_ids != self._invalid_instance_id).sum()
        self.false_positives += (matched_target_ids == self._invalid_instance_id).sum()
        self.false_negatives += (matched_predicted_ids == self._invalid_instance_id).sum()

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
