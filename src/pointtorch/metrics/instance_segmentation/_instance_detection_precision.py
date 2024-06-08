""" Pointwise mean Intersection over Union of correctly detected instances. """

__all__ = ["InstanceDetectionPrecision"]

from typing import Dict

import torch

from ._instance_segmentation_metric import InstanceSegmentationMetric


class InstanceDetectionPrecision(InstanceSegmentationMetric):
    """
    Computes the instance detection precision on the instance level.

    Args:
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
    """

    def _compute(
        self, matched_target_ids: torch.Tensor, matched_predicted_ids: torch.Tensor, metrics: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Computes and returns the precision.
        """

        true_positives = (matched_target_ids != self._invalid_instance_id).sum()
        false_positives = (matched_target_ids == self._invalid_instance_id).sum()

        return true_positives / (true_positives + false_positives)
