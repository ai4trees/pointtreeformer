""" Pointwise mean Intersection over Union of correctly detected instances. """

__all__ = ["InstanceDetectionF1Score"]

from typing import Dict

import torch

from ._instance_segmentation_metric import InstanceSegmentationMetric


class InstanceDetectionF1Score(InstanceSegmentationMetric):
    """
    Computes the instance detection F1-score on the instance level.

    Args:
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
    """

    def _compute(
        self, matched_target_ids: torch.Tensor, matched_predicted_ids: torch.Tensor, metrics: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Computes and returns the F1-score.
        """

        true_positives = (matched_target_ids != self._invalid_instance_id).sum()
        false_positives = (matched_target_ids == self._invalid_instance_id).sum()
        false_negatives = (matched_predicted_ids == self._invalid_instance_id).sum()

        return 2 * true_positives / (2 * true_positives + false_positives + false_negatives)
