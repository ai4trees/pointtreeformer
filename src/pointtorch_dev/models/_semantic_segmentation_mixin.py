"""Mixin that provides utility functions for semantic segmentation."""

__all__ = ["SemanticSegmentationMixin"]

from typing import Dict, List, Optional

import inflection
import numpy as np
from torchmetrics import MetricCollection, ClasswiseWrapper

from pointtorch_dev.metrics.semantic_segmentation import MultiClassJaccardIndex, MultiClassPrecision, MultiClassRecall

from ._base_model import MetricConfig, StateArrayConfig


class SemanticSegmentationMixin:
    """Mixin that provides utility functions for semantic segmentation."""

    @staticmethod
    def class_to_id(id_to_class: Dict[int, str]) -> Dict[str, int]:
        """
        Reverses mapping of numeric class IDs to class names.

        Args:
            id_to_class: Mapping of numeric class IDs to class names.

        Returns:
            Mapping of class names to numeric class IDs.
        """

        return {class_name: class_id for class_id, class_name in id_to_class.items()}

    @staticmethod
    def semantic_segmentation_state(with_coarse_segmentation: bool = False) -> List[StateArrayConfig]:
        """
        Creates configuration objects for semantic segmentation state arrays to be created in a model using
        :code:`add_state` (see documentation of :code:`BaseModel` for further details).

        Args:
            with_coarse_segmentation: Whether state for coarse semantic segmentation should be included.

        Returns:
            List of state configuration objects.
        """

        state_configs: List[StateArrayConfig] = [
            {
                "key": "semantic_segmentation",
                "default": -1,
                "dtype": np.int64,
                "is_target": False,
            },
            {
                "key": "semantic_segmentation_target",
                "default": -1,
                "dtype": np.int64,
                "is_target": True,
            },
        ]
        if with_coarse_segmentation:
            state_configs.extend(
                [
                    {
                        "key": "coarse_semantic_segmentation",
                        "default": -1,
                        "dtype": np.int64,
                        "is_target": False,
                    },
                    {
                        "key": "coarse_semantic_segmentation_target",
                        "default": -1,
                        "dtype": np.int64,
                        "is_target": True,
                    },
                ]
            )

        return state_configs

    def semantic_segmentation_metrics(
        self, id_to_class: Dict[int, str], coarse_id_to_class: Optional[Dict[int, str]] = None
    ) -> List[MetricConfig]:
        """
        Creates configuration objects for semantic segmentation metrics to be added to a model using :code:`add_metric`
        (see documentation of :code:`BaseModel` for further details).

        Args:
            id_to_class: Mapping of numeric class IDs to class names.
            coarse_id_to_class: Mapping of coarse numeric class IDs to class names. If provided, metrics configurations
                for coarse semantic segmentation are included in the output.

        Returns:
            List of metric configuration objects.
        """

        metrics = self.create_semantic_segmentation_metrics(id_to_class)

        metric_configs: List[MetricConfig] = [metrics]

        if coarse_id_to_class is not None:
            coarse_metrics = self.create_semantic_segmentation_metrics(coarse_id_to_class, prefix="coarse")
            metric_configs.append(coarse_metrics)

        return metric_configs

    def create_semantic_segmentation_metrics(
        self, id_to_class: Dict[int, str], prefix: Optional[str] = None
    ) -> MetricConfig:
        """
        Creates semantic segmentation metrics.

        Args:
            id_to_class: Mapping of numeric class IDs to class names.
            prefix: Prefix to be used in the metric names and for selecting the metric inputs. Should be either
                :code:`None` or :code:`"coarse"`.

        Returns:
            Metric configuration representing a metric collection containing IoU, precision, and recall metrics
            (macro-averaged and class-wise).
        """
        class_names = [
            inflection.underscore(class_name.replace(" ", "_")) for _, class_name in sorted(id_to_class.items())
        ]
        num_classes = len(class_names)

        metric_collection = MetricCollection(
            {
                "m_iou": MultiClassJaccardIndex(num_classes=num_classes, average="macro"),
                "m_precision": MultiClassPrecision(num_classes=num_classes, average="macro"),
                "m_recall": MultiClassRecall(num_classes=num_classes, average="macro"),
                "iou": ClasswiseWrapper(
                    MultiClassJaccardIndex(num_classes=num_classes, average="none"),
                    labels=class_names,
                    prefix="iou_",
                ),
                "precision": ClasswiseWrapper(
                    MultiClassPrecision(num_classes=num_classes, average="none"),
                    labels=class_names,
                    prefix="precision_",
                ),
                "recall": ClasswiseWrapper(
                    MultiClassRecall(num_classes=num_classes, average="none"),
                    labels=class_names,
                    prefix="recall_",
                ),
            },
            prefix=f"{prefix}_" if prefix is not None else None,
            compute_groups=[["m_iou", "iou"], ["precision", "recall", "m_precision", "m_recall"]],
        )

        if prefix is not None:
            key = f"{prefix}_semantic_segmentation"
        else:
            key = "semantic_segmentation"

        return {
            "key": key,
            "metric": metric_collection,
            "input_keys": [key, f"{key}_target"],
            "reduce_per_dataset": False,
        }

    def semantic_segmentation_output_columns(self, with_coarse_segmentation: bool = False) -> List[Dict[str, str]]:
        """
        Creates configuration for semantic segmentation output columns to be added to a model using
        :code:`add_output_column` (see documentation of :code:`BaseModel` for further details).

        Args:
            with_coarse_segmentation: Whether output columns for coarse semantic segmentation should be included.

        Returns:
            List of output column configuration objects.
        """

        output_columns = [{"key": "classification_prediction", "column_name": "semantic_segmentation"}]

        if with_coarse_segmentation:
            output_columns.append(
                {"key": "coarse_classification_prediction", "column_name": "coarse_semantic_segmentation"}
            )

        return output_columns
