"""Loss for the ScoreNet module."""

__all__ = ["ScoreNetLoss"]

from typing import Literal, Optional, cast
import torch

from pointtorch.operations.torch import make_labels_consecutive, ravel_multi_index
from ._instance_segmentation_loss import InstanceSegmentationLoss


class ScoreNetLoss(InstanceSegmentationLoss):
    """
    Loss for the ScoreNet module predicting the quality of instance proposals as proposed in `Jiang, Li, et al. \
    "Pointgroup: Dual-Set Point Grouping for 3D Instance Segmentation." Proceedings of the IEEE/CVF Conference on \
    Computer Vision and Pattern recognition. 2020. <https://doi.org/10.1109/CVPR42600.2020.00492>`__.

    Args:
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        unlabeled_instance_id: ID assigned to points without instance labels. These points are ignored when computing
            target IoU scores. Defaults to :code:`None`.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed. Defaults to `"mean"`.
        lower_threshold: Lower cut-off value for the use of soft labels. If the target IoU scores are below this value,
            they are set to 0.
        upper_threshold: Upper cut-off value for the use of soft labels. If the target IoU scores are above this value,
            they are set to 1.
        epsilon: Smoothing term to avoid divisions by zero. Defaults to `1e-8`.
    """

    def __init__(  # pylint: disable=unused-argument
        self,
        *,
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
        lower_threshold: float = 0.25,
        upper_threshold: float = 0.75,
        epsilon: float = 1e-8,
        **kwargs,
    ):
        super().__init__(reduction=reduction)

        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._upper_threshold = upper_threshold
        self._lower_threshold = lower_threshold
        self._cross_entropy_loss = torch.nn.BCEWithLogitsLoss(reduction=reduction)
        self._epsilon = epsilon

    def clip_soft_labels(self, scores: torch.Tensor) -> torch.Tensor:
        r"""
        Clips and rescales the target IoU scores based on :code:`lower_threshold` and :code:`upper_threshold`.

        Args:
            scores: IoU scores to be clipped.

        Returns:
            Clipped IoU scores.

        Shape:
            - :attr:`scores`: :math:`(I)`
            - Output: Same shape as the input.

              | where
              |
              | :math:`I = \text{ number of instances}`
        """

        upper_mask = scores > self._upper_threshold
        lower_mask = scores < self._lower_threshold
        interval_mask = torch.logical_and((lower_mask == 0), (upper_mask == 0))

        clipped_scores = upper_mask.float()

        scaling_factor = 1 / (self._upper_threshold - self._lower_threshold)
        clipped_scores[interval_mask] = scaling_factor * (scores[interval_mask] - self._lower_threshold)

        return clipped_scores

    def _valid_target_mask(self, target_instance_ids: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            Mask for valid instance IDs, excluding :code:`invalid_instance_id` and :code:`unlabeled_instance_id`
            (constructor arguments).
        """

        valid_mask = target_instance_ids != self._invalid_instance_id
        if self._unlabeled_instance_id is not None:
            valid_mask = torch.logical_and(valid_mask, target_instance_ids != self._unlabeled_instance_id)
        return valid_mask

    def compute_target_scores(  # pylint: disable=too-many-locals
        self, instance_proposals: torch.Tensor, instance_proposal_sizes: torch.Tensor, target_instance_ids: torch.Tensor
    ) -> torch.Tensor:
        r"""
        Calculates the clipped IoU scores of the instance proposals with the ground truth instances. These scores are
        used as targets in the loss calculation.

        Args:
            instance_proposals: List of instance proposals, where each proposal is represented by a list of indices of
                the points belonging to that instance proposal.
            target_instance_ids: Ground truth instance IDs for each point.

        Returns:
            Clipped target IoU scores.

        Shape:
            - :attr:`instance_proposals`: List of :math:`I` tensors of shape :math:`(N_i)`.
            - :attr:`target_instance_ids`: :math:`(N)`
            - Output: :math:`(I)`.

              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`I = \text{ number of predicted instances}`
              | :math:`N_i = \text{ number of points belonging to the i-th instance}`
        """

        device = target_instance_ids.device

        if not self._valid_target_mask(target_instance_ids).any():
            return self.clip_soft_labels(torch.zeros(len(instance_proposal_sizes), device=device, dtype=torch.float))

        unique_target_instance_ids, target_sizes = torch.unique(target_instance_ids, return_counts=True, sorted=True)

        valid_target_mask = self._valid_target_mask(unique_target_instance_ids)
        target_sizes = target_sizes[valid_target_mask]
        unique_target_instance_ids = unique_target_instance_ids[valid_target_mask]

        num_proposals = len(instance_proposal_sizes)
        num_targets = len(unique_target_instance_ids)

        target_instance_ids_per_proposal = target_instance_ids[instance_proposals]

        proposal_indices = torch.repeat_interleave(
            torch.arange(num_proposals, device=device, dtype=torch.long), instance_proposal_sizes
        )

        adjusted_instance_proposal_sizes = instance_proposal_sizes.to(dtype=torch.float)
        if self._unlabeled_instance_id is not None:
            unlabeled_point_mask = target_instance_ids_per_proposal == self._unlabeled_instance_id
            if unlabeled_point_mask.any():
                unlabeled_counts = torch.zeros(num_proposals, device=device, dtype=torch.float)
                unlabeled_counts.scatter_add_(
                    0,
                    proposal_indices[unlabeled_point_mask],
                    torch.ones_like(proposal_indices[unlabeled_point_mask], dtype=torch.float),
                )
                adjusted_instance_proposal_sizes = adjusted_instance_proposal_sizes - unlabeled_counts

        valid_mask = self._valid_target_mask(target_instance_ids_per_proposal)
        proposal_indices = proposal_indices[valid_mask]
        target_instance_ids_per_proposal = target_instance_ids_per_proposal[valid_mask]
        target_instance_ids_per_proposal = cast(torch.Tensor, make_labels_consecutive(target_instance_ids_per_proposal))

        intersection = torch.zeros((num_proposals * num_targets), device=device, dtype=torch.float)
        index = ravel_multi_index(
            torch.column_stack([proposal_indices, target_instance_ids_per_proposal]),
            torch.Size((num_proposals, num_targets)),
        )

        intersection.scatter_add_(0, index, torch.ones(len(index), device=device, dtype=torch.float))
        intersection = intersection.reshape(num_proposals, num_targets)

        union = torch.full_like(intersection, fill_value=self._epsilon)
        union += adjusted_instance_proposal_sizes.unsqueeze(-1)
        union += target_sizes.unsqueeze(0)
        union -= intersection
        ious = torch.amax(intersection / union, dim=-1)

        ious = self.clip_soft_labels(ious)

        return ious

    def forward(
        self,
        predicted_scores: torch.Tensor,
        instance_proposals: torch.Tensor,
        instance_proposal_sizes: torch.Tensor,
        target_instance_ids: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Calculates the loss that regresses the quality scores predicted by ScoreNet to the actual IoU scores with the
        ground truth instances.

        Args:
            predicted_scores: Quality scores predicted by ScoreNet for each instance proposal.
            instance_proposals: Tensor of instance proposals, where each proposal is represented by a set of indices of
                the points belonging to that instance proposal.
            instance_proposal_sizes: Number of points belonging to each instance proposal.
            target_instance_ids: Ground truth instance IDs for each point.

        Returns:
            Loss value.

        Shape:
            - :attr:`predicted_scores`: :math:`(I)`.
            - :attr:`instance_proposals`: List of :math:`I` tensors of shape :math:`(N_i)`.
            - :attr:`target_instance_ids`: :math:`(N)`
            - Output: :math:`(I)` if :attr:`self.reduction` is `"none"`. Otherwise, scalar.

              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`I = \text{ number of predicted instances}`
              | :math:`N_i = \text{ number of points belonging to the i-th instance}`
        """

        target_scores = self.compute_target_scores(instance_proposals, instance_proposal_sizes, target_instance_ids)

        return self._cross_entropy_loss(predicted_scores, target_scores)
