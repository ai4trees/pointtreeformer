""" Pointwise mean Intersection over Union of correctly detected instances. """

__all__ = ["InstanceSegmentationMeanIoU"]

from typing import Dict

import torch

from ._instance_segmentation_metric import InstanceSegmentationMetric


class InstanceSegmentationMeanIoU(InstanceSegmentationMetric):
    """
    Computes the pointwise mean Intersection over Union (mIoU) of correctly detected instances.

    Args:
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
    """

    def _compute(
        self, matched_target_ids: torch.Tensor, matched_predicted_ids: torch.Tensor, metrics: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Computes and returns the mean IoU.
        """

        return metrics["iou"][matched_target_ids != self._invalid_instance_id].mean()
