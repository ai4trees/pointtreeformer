"""Pointwise mean precision of target instances."""

__all__ = ["InstanceSegmentationMeanPrecision"]

import torch

from ._instance_segmentation_metric import InstanceSegmentationMetric


class InstanceSegmentationMeanPrecision(InstanceSegmentationMetric):  # pylint: disable=abstract-method
    """
    Computes the pointwise mean precision of target instances.

    Args:
        include_unmatched_instances: Whether target instances that were not matched with a predicted instance
            should be included in the computation of the of the instance segmentation metrics. Defaults to :code:`True`
        average: Defines when averaging is applied. Should be one of the following: :code:`"global"`: Accumulate
            statistics for all instances and average once when :code:`compute` is called |
            :code:`"per_reduce"`: Average instances statistics in every reduce step and average those reduced metric
            values when :code:`compute` is called. Defaults to :code:`"global"`.
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
    """

    def _compute(
        self,
        tp_per_target: torch.Tensor,
        fp_per_target: torch.Tensor,
        fn_per_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes and returns the metric.

        Args:
            tp_per_target: Number of true positive points for each target instance (targets not matched to any
                prediction are excluded if :code:`include_unmatched_instances` is :code:`False`).
            fp_per_target: Number of false positive points for each target instance (targets not matched to any
                prediction are excluded if :code:`include_unmatched_instances` is :code:`False`).
            fn_per_target: Number of false negatives points for each target instance (targets not matched to any
                prediction are excluded if :code:`include_unmatched_instances` is :code:`False`).

        Shape:
            - :attr:`tp_per_target`: :math:`(T)`.
            - :attr:`fp_per_target`: :math:`(T)`
            - :attr:`fn_per_target`: :math:`(T)`

            | where
            |
            | :math:`N` = number of target instances
        """

        return (
            torch.where((tp_per_target + fp_per_target) > 0, tp_per_target / (tp_per_target + fp_per_target), torch.nan)
        ).nanmean()
