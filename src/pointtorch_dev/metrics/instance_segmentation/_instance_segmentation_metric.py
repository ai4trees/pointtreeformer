""" Base class for implementing instance segmentation metrics. """

__all__ = ["InstanceSegmentationMetric"]

import abc
from typing import Dict, Optional, cast

import torch
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat

from pointtorch.operations.torch import make_labels_consecutive
from ._match_instances import match_instances


class InstanceSegmentationMetric(Metric, abc.ABC):
    """
    Base class for implementing instance segmentation metrics.

    Args:
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
    """

    is_differentiable: Optional[bool] = None
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def __init__(self, invalid_instance_id: int = -1):
        super().__init__()
        self._invalid_instance_id = invalid_instance_id

        self.add_state("prediction", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")
        self.add_state("iou_tp_instances", default=[], dist_reduce_fx="cat")
        self.add_state("precision_tp_instances", default=[], dist_reduce_fx="cat")
        self.add_state("recall_tp_instances", default=[], dist_reduce_fx="cat")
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
            | :math:`N = \text{ number of points}`
        """

        if len(target) != len(prediction):
            raise ValueError("Target and prediction must have the same length.")

        self.prediction.append(prediction)
        self.target.append(target)

        if reduce:
            self._reduce_metrics()

    def compute(self) -> torch.Tensor:
        """
        Computes and returns the mean IoU.
        """

        self._reduce_metrics()

        metrics_tp_instances = {}
        for key, vals in [
            ("iou", self.iou_tp_instances),
            ("precision", self.precision_tp_instances),
            ("recall", self.recall_tp_instances),
        ]:
            if len(vals) > 0:
                metrics_tp_instances[key] = torch.concatenate(vals)
            else:
                metrics_tp_instances[key] = torch.empty((0), device=self.true_positives.device, dtype=torch.float)

        val = self._compute(self.true_positives, self.false_positives, self.false_negatives, metrics_tp_instances)

        return val

    def _reduce_metrics(self):
        if len(self.prediction) == 0:
            return

        prediction = dim_zero_cat(self.prediction)
        target = dim_zero_cat(self.target)

        self.prediction.clear()
        self.target.clear()

        prediction[prediction != self._invalid_instance_id] = cast(
            torch.Tensor, make_labels_consecutive(prediction[prediction != self._invalid_instance_id])
        )
        target[target != self._invalid_instance_id] = cast(
            torch.Tensor, make_labels_consecutive(target[target != self._invalid_instance_id])
        )

        matched_target_ids, matched_predicted_ids, metrics = match_instances(prediction, target)

        self.true_positives += (matched_target_ids != self._invalid_instance_id).sum()
        self.false_positives += (matched_target_ids == self._invalid_instance_id).sum()
        self.false_negatives += (matched_predicted_ids == self._invalid_instance_id).sum()

        metrics_tp_instances = {}
        for key, value in metrics.items():
            metrics_tp_instances[key] = value[matched_target_ids != self._invalid_instance_id]

        self.iou_tp_instances.append(metrics_tp_instances["iou"])
        self.precision_tp_instances.append(metrics_tp_instances["precision"])
        self.recall_tp_instances.append(metrics_tp_instances["recall"])

    @abc.abstractmethod
    def _compute(
        self,
        true_positives: torch.Tensor,
        false_positives: torch.Tensor,
        false_negatives: torch.Tensor,
        metrics_tp_instances: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Computes and returns the metric.

        Args:
            true_positives: Number of true positive instances.
            false_positives: Number of false positive instances.
            false_negatives: Number of false negative instance.
            matched_predicted_ids: ID of the matching predicted instance for each target instance. Target instances that
                are not matched to a predicted instance are assigned :code:`invalid_tree_id`.
            metrics_tp_instances: Dictionary of matching metrics for each predicted instance.  The keys are
                `"iou"`, `"precision"`, `"recall"`. The values are tensors whose length is equal to the number of
                correctly predicted instances and that contain the pointwise IoU, precision, and recall with regard to
                the matched ground-truth instances.
        """
