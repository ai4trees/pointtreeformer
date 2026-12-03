"""Instance detection F1-score."""

__all__ = ["InstanceDetectionF1Score"]

import torch

from ._instance_detection_metric import InstanceDetectionMetric


class InstanceDetectionF1Score(InstanceDetectionMetric):  # pylint: disable=abstract-method
    """
    Computes the instance detection F1-score on the instance level.
    """

    def _compute(
        self,
        true_positives: torch.Tensor,
        false_positives: torch.Tensor,
        false_negatives: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes and returns the F1-score.

        Args:
            true_positives: Number of true positive instances.
            false_positives: Number of false positive instances.
            false_negatives: Number of false negative instance.
        """

        return 2 * true_positives / (2 * true_positives + false_positives + false_negatives)
