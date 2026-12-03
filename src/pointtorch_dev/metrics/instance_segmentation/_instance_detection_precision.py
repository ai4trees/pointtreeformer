"""Instance detection precision."""

__all__ = ["InstanceDetectionPrecision"]

import torch

from ._instance_detection_metric import InstanceDetectionMetric


class InstanceDetectionPrecision(InstanceDetectionMetric):  # pylint: disable=abstract-method
    """
    Computes the instance detection precision on the instance level.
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
