""" Pointwise mean Intersection over Union of correctly detected instances. """

__all__ = ["InstanceSegmentationMeanPrecision"]

from typing import Dict

import torch

from ._instance_segmentation_metric import InstanceSegmentationMetric


class InstanceSegmentationMeanPrecision(InstanceSegmentationMetric):
    """
    Computes the pointwise mean precision of correctly detected instances.

    Args:
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
    """

    def _compute(
        self,
        true_positives: torch.Tensor,
        false_positives: torch.Tensor,
        false_negatives: torch.Tensor,
        metrics_tp_instances: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Computes and returns the mean precision.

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

        return metrics_tp_instances["precision"].mean()
