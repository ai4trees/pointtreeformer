"""Mixin that provides utility functions for semantic segmentation."""

__all__ = ["SemanticSegmentationMixin"]

from typing import Any, cast, Dict, List, Optional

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
    def semantic_segmentation_state(coarse_head_names: Optional[List[str]] = None) -> List[StateArrayConfig]:
        """
        Creates configuration objects for semantic segmentation state arrays to be created in a model using
        :code:`add_state` (see documentation of :code:`BaseModel` for further details).

        Args:
            coarse_head_names: Names of coarse semantic segmentation heads for which to create additional state arrays.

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
        for coarse_head_name in coarse_head_names or []:
            state_configs.extend(
                [
                    {
                        "key": f"semantic_segmentation_{coarse_head_name}",
                        "default": -1,
                        "dtype": np.int64,
                        "is_target": False,
                    },
                    {
                        "key": f"semantic_segmentation_{coarse_head_name}_target",
                        "default": -1,
                        "dtype": np.int64,
                        "is_target": True,
                    },
                ]
            )

        return state_configs

    def semantic_segmentation_metrics(
        self,
        id_to_class: Dict[int, str],
        coarse_id_to_class: Optional[Dict[str, Dict[int, str]]] = None,
        unlabeled_class_id: Optional[int] = None,
    ) -> List[MetricConfig]:
        """
        Creates configuration objects for semantic segmentation metrics to be added to a model using :code:`add_metric`
        (see documentation of :code:`BaseModel` for further details).

        Args:
            id_to_class: Mapping of numeric class IDs to class names.
            coarse_id_to_class: Mapping from coarse numeric class IDs to class names for each coarse
                segmentation head. If provided, metric configurations for the coarse semantic segmentation heads are
                included in the output.
            unlabeled_class_id: Class ID that is assigned to unlabeled points that should be ignored in the metric
                computation.

        Returns:
            List of metric configuration objects.
        """

        metrics = self.create_semantic_segmentation_metrics(id_to_class, unlabeled_class_id=unlabeled_class_id)

        metric_configs: List[MetricConfig] = [metrics]

        if coarse_id_to_class is not None:
            for coarse_head_name, coarse_id_to_class_mapping in coarse_id_to_class.items():
                coarse_metrics = self.create_semantic_segmentation_metrics(
                    coarse_id_to_class_mapping,
                    key=coarse_head_name,
                    unlabeled_class_id=unlabeled_class_id,
                )
                metric_configs.append(coarse_metrics)

        return metric_configs

    def create_semantic_segmentation_metrics(
        self,
        id_to_class: Dict[int, str],
        key: Optional[str] = None,
        unlabeled_class_id: Optional[int] = None,
    ) -> MetricConfig:
        """
        Creates semantic segmentation metrics.

        Args:
            id_to_class: Mapping of numeric class IDs to class names.
            key: Key to be used in the metric names and for selecting the metric inputs. Should be either :code:`None`
                or :code:`"coarse"`.
            unlabeled_class_id: Class ID that is assigned to unlabeled points that should be ignored in the metric
                computation.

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
                "m_iou": MultiClassJaccardIndex(
                    num_classes=num_classes, average="macro", ignore_index=unlabeled_class_id
                ),
                "m_precision": MultiClassPrecision(
                    num_classes=num_classes, average="macro", ignore_index=unlabeled_class_id
                ),
                "m_recall": MultiClassRecall(num_classes=num_classes, average="macro", ignore_index=unlabeled_class_id),
                "iou": ClasswiseWrapper(
                    MultiClassJaccardIndex(num_classes=num_classes, average="none", ignore_index=unlabeled_class_id),
                    labels=class_names,
                    prefix="iou_",
                ),
                "precision": ClasswiseWrapper(
                    MultiClassPrecision(num_classes=num_classes, average="none", ignore_index=unlabeled_class_id),
                    labels=class_names,
                    prefix="precision_",
                ),
                "recall": ClasswiseWrapper(
                    MultiClassRecall(num_classes=num_classes, average="none", ignore_index=unlabeled_class_id),
                    labels=class_names,
                    prefix="recall_",
                ),
            },
            prefix=f"{key}_" if key is not None else None,
            compute_groups=[["m_iou", "iou"], ["precision", "recall", "m_precision", "m_recall"]],
        )

        if key is not None:
            prediction_key = f"semantic_segmentation_{key}"
            target_key = f"semantic_segmentation_{key}_target"
        else:
            prediction_key = "semantic_segmentation"
            target_key = "semantic_segmentation_target"

        return {
            "key": prediction_key,
            "metric": metric_collection,
            "input_keys": [prediction_key, target_key],
            "reduce_per_dataset": False,
        }

    def semantic_segmentation_output_columns(
        self, coarse_head_names: Optional[List[str]] = None
    ) -> List[Dict[str, str]]:
        """
        Creates configuration for semantic segmentation output columns to be added to a model using
        :code:`add_output_column` (see documentation of :code:`BaseModel` for further details).

        Args:
            coarse_head_names: Names of coarse semantic segmentation heads for which to create additional output
                columns.

        Returns:
            List of output column configuration objects.
        """

        output_columns = [{"key": "classification_prediction", "column_name": "semantic_segmentation"}]

        for coarse_head_name in coarse_head_names or []:
            column_name = f"semantic_segmentation_{coarse_head_name}"
            output_key = f"classification_{coarse_head_name}_prediction"

            output_columns.append({"key": output_key, "column_name": column_name})

        return output_columns

    def _labeling_types_for_batch(
        self, batch: Dict[str, Any], labeling_types: Optional[Dict[str, str]] = None
    ) -> Optional[List[str]]:
        """
        Retrieves the semantic labeling types of each batch item in a batch.

        Args:
            batch: A dictionary the batch for which to retrieve the labeling types. Must at least contain the key
                :code:`"dataset_id"`.
            labeling_types: Dictionary mapping dataset IDs to labeling types.

        Returns:
            List of labeling types with one entry per batch item or :code:`None` if :code:`labeling_types` is
            :code:`None`.
        """

        if labeling_types is None:
            return None
        return [labeling_types[dataset_id] for dataset_id in cast(List[str], batch["dataset_id"])]
