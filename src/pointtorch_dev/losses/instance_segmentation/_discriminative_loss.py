""" Discriminative loss function. """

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

    def forward(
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

        losses = []
        unique_batch_indices = torch.unique(batch_indices)
        for batch_idx in unique_batch_indices:
            batch_mask = batch_indices == batch_idx
            target_instance_ids = target[batch_mask]
            predicted_embeddings = prediction[batch_mask]
            loss = self.discriminative_loss_single_batch_item(predicted_embeddings, target_instance_ids)
            losses.append(loss)

        return self._reduce_loss(torch.stack(losses))

    def discriminative_loss_single_batch_item(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Computes the discriminative loss for a single batch item.

        Args:
            prediction: The prediction tensor, i.e., the predicted embedding vectors for each point in the batch item.
            target: The target tensor, i.e., the target instance IDs for each point in the batch item.

        Returns:
            Loss value.

        Shape:
            - :attr:`prediction`: :math:`(N, D)`
            - :attr:`target`: :math:`(N)`
            - Output: Scalar loss value.

              | where
              |
              | :math:`N = \text{ number of points in the batch item}`
              | :math:`D = \text{ number of embedding dimensions}`
        """

        device = prediction.device

        unique_instance_ids, inverse_indices, counts = torch.unique(target, return_inverse=True, return_counts=True)
        num_instances = len(unique_instance_ids)

        if num_instances == 0:
            loss_var = torch.tensor(0, device=device, dtype=torch.float)
            loss_dist = torch.tensor(0, device=device, dtype=torch.float)
            loss_reg = torch.tensor(0, device=device, dtype=torch.float)
        else:
            cluster_means = scatter(prediction, inverse_indices, dim=0, reduce="sum") / (
                counts.unsqueeze(-1) + self._epsilon
            )
            cluster_means_per_point = cluster_means[inverse_indices]

            ### Calculate loss_var
            distance = torch.norm(prediction - cluster_means_per_point, p=1, dim=1)
            distance = torch.clip(distance - self._delta_var, min=0.0)
            distance = torch.square(distance)
            loss_var = scatter(distance, inverse_indices, dim=0, reduce="sum")
            loss_var = loss_var / (counts + 1e-8)
            loss_var = loss_var.sum() / float(num_instances)

            ### Calculate loss_dist
            if num_instances > 1:
                cluster_mean_dists = torch.cdist(cluster_means, cluster_means, p=1).reshape(-1)
                # Filter out zeros from same cluster subtraction
                cluster_mean_dists = cluster_mean_dists[torch.eye(num_instances, device=device).reshape(-1) == 0]

                cluster_mean_dists = torch.clip(2 * self._delta_dist - cluster_mean_dists, min=0.0)
                cluster_mean_dists = torch.square(cluster_mean_dists)
                loss_dist = torch.mean(cluster_mean_dists)
            else:
                loss_dist = torch.tensor(0, device=device, dtype=torch.float)

            ### Calculate loss_reg
            loss_reg = torch.mean(torch.norm(cluster_means, p=1, dim=1))

        loss_var = self._weight_var * loss_var
        loss_dist = self._weight_dist * loss_dist
        loss_reg = self._weight_reg * loss_reg

        return loss_var + loss_dist + loss_reg
