"""Mixin that provides utility functions for instance segmentation."""

__all__ = ["InstanceSegmentationMixin"]

from typing import Dict, List, Literal, Optional

import numpy as np
from torchmetrics import MetricCollection

from pointtorch_dev.metrics.instance_segmentation import (
    InstanceDetectionF1Score,
    InstanceDetectionPrecision,
    InstanceDetectionRecall,
    InstanceSegmentationMeanIoU,
    InstanceSegmentationMeanPrecision,
    InstanceSegmentationMeanRecall,
)

from ._base_model import MetricConfig, StateArrayConfig


class InstanceSegmentationMixin:
    """Mixin that provides utility functions for instance segmentation."""

    def instance_segmentation_state(self, invalid_instance_id: int) -> List[StateArrayConfig]:
        """
        Creates configuration objects for instance segmentation state to be created in a model using :code:`add_state`
        (see documentation of :code:`BaseModel` for furthern details).

        Args:
            invalid_instance_id: Instance ID that is assigned to points not belonging to any instance and used as the
                default value for initializing the state arrays.

        Returns:
            List of state configuration objects.
        """

        state_configs: List[StateArrayConfig] = [
            {
                "key": "instance_segmentation",
                "default": invalid_instance_id,
                "dtype": np.int64,
                "is_target": False,
            },
            {
                "key": "instance_segmentation_target",
                "default": invalid_instance_id,
                "dtype": np.int64,
                "is_target": True,
            },
        ]

        return state_configs

    def instance_segmentation_metrics(  # pylint: disable=too-many-positional-arguments
        self,
        detection_metric_matching_method: Literal[
            "for_ai_net",
            "panoptic_segmentation",
            "tree_learn",
        ],
        detection_metric_count_fp_if_matched_with_fn: bool,
        segmentation_metric_matching_method: Literal[
            "for_ai_net", "for_ai_net_coverage", "panoptic_segmentation", "tree_learn"
        ],
        detection_metric_average: Literal["global", "per_point_cloud"],
        segmentation_metric_average: Literal["global", "per_point_cloud"],
        invalid_instance_id: int,
        *,
        unlabeled_instance_id: Optional[int] = None,
    ) -> List[MetricConfig]:
        """
        Creates configuration objects for instance segmentation metrics to be added to a model using :code:`add_model`
        (see documentation of :code:`BaseModel` for furthern details).

        Args:
            detection_metric_matching_method: Instance matching method to be used for computing instance detection
                metrics: :code:`"for_ai_net"` | :code:`"panoptic_segmentation"` | :code:`"tree_learn"`.
            detection_metric_count_fp_if_matched_with_fn: Whether unmatched predicted instances should be counted as
                false positives even if they are the mutual best-IoU match of an unmatched (false negative) target
                instance.
            segmentation_metric_matching_method: Instance matching method to be used for computing instance detection
                metrics: :code:`"for_ai_net"` | :code:`"for_ai_net_coverage"` | :code:`"panoptic_segmentation"` |
                :code:`"tree_learn"`.
            detection_metric_average: Averaging mode for instance detection metrics:
                :code:`"global"` | :code:`"per_point_cloud"`.
            segmentation_metric_average: Averaging mode for instance segmentation metrics:
                :code:`"global"` | :code:`"per_point_cloud"`.
            invalid_instance_id: Instance ID that is assigned to points not belonging to any instance.
            unlabeled_instance_id: Instace ID that is assigned to unlabeled points that should not contribute to the
                metric computation. Defaults to :code:`None`.

        Returns:
            List of metric configuration objects.
        """

        metric_collection = MetricCollection(
            {
                "instance_detection_f1_score": InstanceDetectionF1Score(
                    average="per_reduce" if detection_metric_average == "per_point_cloud" else "global",
                    invalid_instance_id=invalid_instance_id,
                    unlabeled_instance_id=unlabeled_instance_id,
                    matching_method=detection_metric_matching_method,
                    count_fp_if_matched_with_fn=detection_metric_count_fp_if_matched_with_fn,
                ),
                "instance_detection_precision": InstanceDetectionPrecision(
                    average="per_reduce" if detection_metric_average == "per_point_cloud" else "global",
                    invalid_instance_id=invalid_instance_id,
                    unlabeled_instance_id=unlabeled_instance_id,
                    matching_method=detection_metric_matching_method,
                    count_fp_if_matched_with_fn=detection_metric_count_fp_if_matched_with_fn,
                ),
                "instance_detection_recall": InstanceDetectionRecall(
                    average="per_reduce" if detection_metric_average == "per_point_cloud" else "global",
                    invalid_instance_id=invalid_instance_id,
                    unlabeled_instance_id=unlabeled_instance_id,
                    matching_method=detection_metric_matching_method,
                    count_fp_if_matched_with_fn=detection_metric_count_fp_if_matched_with_fn,
                ),
                "instance_segmentation_m_iou": InstanceSegmentationMeanIoU(
                    average="per_reduce" if segmentation_metric_average == "per_point_cloud" else "global",
                    invalid_instance_id=invalid_instance_id,
                    unlabeled_instance_id=unlabeled_instance_id,
                    matching_method=segmentation_metric_matching_method,
                ),
                "instance_segmentation_m_precision": InstanceSegmentationMeanPrecision(
                    average="per_reduce" if segmentation_metric_average == "per_point_cloud" else "global",
                    invalid_instance_id=invalid_instance_id,
                    unlabeled_instance_id=unlabeled_instance_id,
                    matching_method=segmentation_metric_matching_method,
                ),
                "instance_segmentation_m_recall": InstanceSegmentationMeanRecall(
                    average="per_reduce" if segmentation_metric_average == "per_point_cloud" else "global",
                    invalid_instance_id=invalid_instance_id,
                    unlabeled_instance_id=unlabeled_instance_id,
                    matching_method=segmentation_metric_matching_method,
                ),
            },
            compute_groups=[
                ["instance_detection_f1_score", "instance_detection_precision", "instance_detection_recall"],
                ["instance_segmentation_m_iou", "instance_segmentation_m_precision", "instance_segmentation_m_recall"],
            ],
        )

        metric_configs: List[MetricConfig] = [
            {
                "key": "instance_segmentation",
                "metric": metric_collection,
                "input_keys": ["instance_segmentation", "instance_segmentation_target"],
                "reduce_per_dataset": True,
            }
        ]

        return metric_configs

    def instance_segmentation_output_columns(self) -> List[Dict[str, str]]:
        """
        Creates configuration for instance segmentation output columns to be added to a model using
        :code:`add_output_column` (see documentation of :code:`BaseModel` for furthern details).

        Returns:
            List of output column configuration objects.
        """

        output_columns = [{"key": "instance_id_prediction", "column_name": "instance_segmentation"}]

        return output_columns
