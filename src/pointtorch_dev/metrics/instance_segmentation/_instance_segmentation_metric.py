"""Base class for implementing instance segmentation metrics."""

__all__ = ["InstanceSegmentationMetric"]

import abc
from typing import Literal, Optional, cast

import torch
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat

from pointtorch.metrics.instance_segmentation import match_instances
from pointtorch.operations.torch import make_labels_consecutive


class InstanceSegmentationMetric(Metric, abc.ABC):
    """
    Base class for implementing instance segmentation metrics.

    Args:
        include_unmatched_instances: Whether target instances that were not matched with a predicted instance
            should be included in the computation of the of the instance segmentation metrics. Defaults to :code:`True`
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
        unlabeled_instance_id: Instace ID that is assigned to unlabeled points that should not contribute to the metric
            computation. Defaults to :code:`None`.
        matching_method: Instance matching method to be used: :code:`"for_ai_net"` | :code:`"for_ai_net_coverage"` |
            :code:`"panoptic_segmentation"` | :code:`"tree_learn"`. For more details, see
            `pointtorch.metrics.instance_segmentation.match_instances \
            <https://ai4trees.github.io/pointtorch/main/pointtorch.metrics.instance_segmentation.html#pointtorch.\
metrics.instance_segmentation.match_instances>`__
    """

    is_differentiable: Optional[bool] = None
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def __init__(
        self,
        include_unmatched_instances: bool = True,
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        matching_method: Literal[
            "for_ai_net", "for_ai_net_coverage", "panoptic_segmentation", "tree_learn"
        ] = "for_ai_net_coverage",
    ):
        super().__init__()
        self._include_unmatched_instances = include_unmatched_instances
        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._matching_method = matching_method

        self.add_state("prediction", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")
        self.add_state("tp_per_target", default=[], dist_reduce_fx="cat")
        self.add_state("fp_per_target", default=[], dist_reduce_fx="cat")
        self.add_state("fn_per_target", default=[], dist_reduce_fx="cat")

    def update(
        self, prediction: torch.Tensor, target: torch.Tensor, reduce: bool = False
    ):  # pylint: disable=arguments-differ
        r"""
        Updates the metric with additional predictions and targets.

        Args:
            prediction: Predicted instance IDs for each point.
            target: Ground truth instance IDs for each point.
            reduce: Whether the state of this metric can be reduced after the current update. If the :code:`update`
                method is called multiple times for different parts of the same point cloud and instances may be split
                across multiple point cloud parts, this should only be set to :code:`True` for the call of
                :code:`update` corresponding to the last point cloud part. If instances
                are not split across multiple calls of :code:`update` , this option can always be set to :code:`True`
                to avoid caching the predictions until :code:`compute` is called. Defaults to :code:`False`, which
                always produces correct results but may lead to increased memory usage due to caching of the
                predictions.

        Raises:
            ValueError: If the length of :code:`prediction` and :code:`target` do not match.

        Shape:
            - :attr:`prediction`: :math:`(N)`.
            - :attr:`target`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """

        if len(target) != len(prediction):
            raise ValueError("Target and prediction must have the same length.")

        if self._unlabeled_instance_id is not None:
            labeled_indices = torch.nonzero(target != self._unlabeled_instance_id, as_tuple=False).flatten()
            prediction = prediction[labeled_indices]
            target = target[labeled_indices]

        cast(list, self.prediction).append(prediction)
        cast(list, self.target).append(target)

        if reduce:
            self._reduce_metrics()

    def compute(self) -> torch.Tensor:
        """
        Computes and returns the mean IoU.
        """

        self._reduce_metrics()

        if len(cast(torch.Tensor, self.tp_per_target)) == 0:
            return torch.tensor(torch.nan, device=self.device)

        return self._compute(
            dim_zero_cat(cast(list, self.tp_per_target)),
            dim_zero_cat(cast(list, self.fp_per_target)),
            dim_zero_cat(cast(list, self.fn_per_target)),
        )

    def _reduce_metrics(self):
        if len(cast(list, self.prediction)) == 0:
            return

        prediction = dim_zero_cat(cast(list, self.prediction))
        target = dim_zero_cat(cast(list, self.target))

        cast(list, self.prediction).clear()
        cast(list, self.target).clear()

        prediction = cast(
            torch.Tensor,
            make_labels_consecutive(
                prediction, ignore_id=self._invalid_instance_id, start_id=self._invalid_instance_id + 1
            ),
        )
        target = cast(
            torch.Tensor,
            make_labels_consecutive(
                target, ignore_id=self._invalid_instance_id, start_id=self._invalid_instance_id + 1
            ),
        )

        _, matched_predicted_ids, metrics = match_instances(
            target, prediction, invalid_instance_id=self._invalid_instance_id, method=self._matching_method
        )

        metrics_target_instances = {}
        if not self._include_unmatched_instances:
            for key, value in metrics.items():
                metrics_target_instances[key] = value[matched_predicted_ids != self._invalid_instance_id]
        else:
            metrics_target_instances = metrics

        cast(list, self.tp_per_target).append(metrics_target_instances["tp"])
        cast(list, self.fp_per_target).append(metrics_target_instances["fp"])
        cast(list, self.fn_per_target).append(metrics_target_instances["fn"])

    @abc.abstractmethod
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
