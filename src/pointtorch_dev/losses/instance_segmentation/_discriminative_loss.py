"""Discriminative loss function."""

__all__ = ["DiscriminativeLoss"]

from typing import Literal, Optional

import torch
from torch_scatter import scatter

from ._instance_segmentation_loss import InstanceSegmentationLoss


class DiscriminativeLoss(InstanceSegmentationLoss):
    r"""
    Discriminative loss function as proposed in `Xinlong Wang, et al. "Associatively Segmenting Instances and \
    Semantics in Point Clouds." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition \
    (2019). <https://ieeexplore.ieee.org/document/8953321>`_.

    Args:
        delta_var: Cutoff to be used for the intra-cluster variance loss :math:`L_{var}`. Defaults to 0.5.
        delta_dist: Cutoff to be used for the inter-cluster distance loss :math:`L_{dist}`. Defaults to 1.5.
        weight_var: Rescaling factor for the intra-cluster variance loss :math:`L_{var}`. Defaults to 1.
        weight_dist: Rescaling factor for the inter-cluster distance loss :math:`L_{dist}`. Defaults to 0.001.
        weight_reg: Rescaling factor for the regularization loss :math:`L_{reg}`. Defaults to 1.
        epsilon: Smoothing term to avoid divisions by zero. Defaults to `1e-8`.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed. Defaults to `"mean"`.
    """

    def __init__(
        self,
        *,
        delta_var: float = 0.5,
        delta_dist: float = 1.5,
        epsilon: float = 1e-8,
        reduction: Literal["mean", "sum", "none"] = "mean",
        weight_var: float = 1.0,
        weight_dist: float = 1.0,
        weight_reg: float = 0.001,
    ):
        super().__init__(reduction=reduction)
        self._delta_var = delta_var
        self._delta_dist = delta_dist
        self._epsilon = epsilon
        self._reduction = reduction
        self._weight_var = weight_var
        self._weight_dist = weight_dist
        self._weight_reg = weight_reg

    def forward(  # pylint: disable=too-many-locals
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        batch_indices: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Computes the discriminative loss.

        Args:
            prediction: The prediction tensor, i.e., the predicted embedding vectors for each point.
            target: The target tensor, i.e., the target instance IDs for each point.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            mask: Boolean mask indicating which points to include in the loss computation.

        Returns:
            Loss value.

        Shape:
            - :attr:`prediction`: :math:`(N, D)`
            - :attr:`target`: :math:`(N)`
            - :attr:`mask`: :math:`(N)`
            - Output: :math:`(B)` if :attr:`self.reduction` is `"none"`. Otherwise, scalar.

              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`D = \text{ number of embedding dimensions}`
              | :math:`B = \text{ batch size}`
        """

        if mask is not None:
            prediction = prediction[mask]
            target = target[mask]
            batch_indices = batch_indices[mask]

        device = prediction.device

        unique_instance_ids, inverse_indices, points_per_instance = torch.unique(
            torch.column_stack((batch_indices, target)), return_inverse=True, return_counts=True, dim=0
        )
        batch_indices_instances = unique_instance_ids[:, 0]
        point_cloud_sizes_instances = scatter(
            torch.ones_like(batch_indices_instances), batch_indices_instances, reduce="sum"
        )

        num_instances = len(unique_instance_ids)

        if num_instances == 0:
            loss_var = torch.tensor(0, device=device, dtype=torch.float)
            loss_dist = torch.tensor(0, device=device, dtype=torch.float)
            loss_reg = torch.tensor(0, device=device, dtype=torch.float)
        else:
            cluster_means = scatter(prediction, inverse_indices, dim=0, reduce="sum") / points_per_instance.unsqueeze(
                -1
            )

            ### Calculate loss_var
            distance = torch.norm(prediction - cluster_means[inverse_indices], p=1, dim=1)
            distance = torch.clip(distance - self._delta_var, min=0.0)
            distance = torch.square(distance)
            loss_var = scatter(distance, inverse_indices, dim=0, reduce="sum")
            loss_var = loss_var / points_per_instance
            loss_var = scatter(loss_var, batch_indices_instances, reduce="mean")

            ### Calculate loss_dist
            neighbor_indices = (
                torch.arange(num_instances, dtype=torch.long, device=device)
                .repeat(num_instances)
                .reshape(num_instances, num_instances)
            )
            # mask instances from other batch items
            cluster_mask = batch_indices_instances.reshape(num_instances, 1) == batch_indices_instances.reshape(
                1, num_instances
            )
            # mask instance distances to themselves (if there is more than one instance in the batch item)
            cluster_mask.fill_diagonal_(False)
            neighbor_indices = neighbor_indices.reshape(-1)[cluster_mask.reshape(-1)]

            cluster_mean_dists = torch.linalg.vector_norm(  # pylint: disable=not-callable
                cluster_means.repeat_interleave(cluster_mask.sum(dim=-1), dim=0) - cluster_means[neighbor_indices],
                ord=1,
                dim=-1,
            )

            cluster_mean_dists = torch.clip(2 * self._delta_dist - cluster_mean_dists, min=0.0)
            cluster_mean_dists = torch.square(cluster_mean_dists)

            loss_dist = torch.zeros(len(point_cloud_sizes_instances), device=device, dtype=cluster_mean_dists.dtype)
            scatter(
                cluster_mean_dists,
                batch_indices_instances.repeat_interleave(cluster_mask.sum(dim=-1), dim=0),
                out=loss_dist,
                reduce="mean",
            )

            ### Calculate loss_reg
            loss_reg = scatter(torch.norm(cluster_means, p=1, dim=1), batch_indices_instances, reduce="mean")

        loss_var = self._weight_var * loss_var
        loss_dist = self._weight_dist * loss_dist
        loss_reg = self._weight_reg * loss_reg

        loss = loss_var + loss_dist + loss_reg

        return self._reduce_loss(loss)
