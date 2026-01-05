"""Instance detection precision."""

__all__ = ["InstanceDetectionPrecision"]

import torch

from ._instance_detection_metric import InstanceDetectionMetric


class InstanceDetectionPrecision(InstanceDetectionMetric):
    """
    Computes the instance detection precision on the instance level.

    Args:
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
    """

    def _compute(
        self,
        true_positives: torch.Tensor,
        false_positives: torch.Tensor,
        false_negatives: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes and returns the precision.

        Args:
            true_positives: Number of true positive instances.
            false_positives: Number of false positive instances.
            false_negatives: Number of false negative instance.
        """

        return true_positives / (true_positives + false_positives)
