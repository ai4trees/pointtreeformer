""" Base class for implementing instance segmentation metrics. """

__all__ = ["InstanceSegmentationMetric"]

import abc
from typing import Dict, Optional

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

    def update(self, prediction: torch.Tensor, target: torch.Tensor):  # pylint: disable=arguments-differ
        r"""
        Updates the metric with additional predictions and targets.

        Args:
            prediction: Predicted instance IDs for each point.
            target: Ground truth instance IDs for each point.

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

    def compute(self) -> torch.Tensor:
        """
        Computes and returns the mean IoU.
        """

        prediction = dim_zero_cat(self.prediction)
        target = dim_zero_cat(self.target)

        prediction[prediction != self._invalid_instance_id] = make_labels_consecutive(
            prediction[prediction != self._invalid_instance_id]
        )
        target[target != self._invalid_instance_id] = make_labels_consecutive(
            target[target != self._invalid_instance_id]
        )

        matched_target_ids, matched_predicted_ids, metrics = match_instances(prediction, target)

        return self._compute(matched_target_ids, matched_predicted_ids, metrics)

    @abc.abstractmethod
    def _compute(
        self, matched_target_ids: torch.Tensor, matched_predicted_ids: torch.Tensor, metrics: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Computes and returns the metric.

        Args:
            matched_target_ids: ID of the matching target instance for each predicted instance. Predicted instances that
                are not matched to a target instance are assigned :code:`invalid_tree_id`.
            matched_predicted_ids: ID of the matching predicted instance for each target instance. Target instances that
                are not matched to a predicted instance are assigned :code:`invalid_tree_id`.
            metrics: Dictionary of matching metrics for each predicted instance.  The keys are `"iou"`, `"precision"`,
                `"recall"`. The values are tensors whose length is equal to the number of predicted instances and that
                contain the IoU, precision, and recall between the matched instances. For predicted instances not
                matched to any target, the metric values are set to zero.
        """
