""" Instance segmentation head that predicts offset vectors towards the instance center. """

__all__ = ["InstanceOffsetHead"]

from typing import List, Optional, Tuple

import torch

from pointtorch.losses.instance_segmentation import OffsetRegressionLoss, OffsetDirectionLoss
from pointtorch.models import PointMLP
from pointtorch.operations.torch import region_growing


class InstanceOffsetHead(PointMLP):
    """
    Instance segmentation head that predicts offset vectors towards the instance center as proposed in `Jiang, Li, et \
    al. "Pointgroup: Dual-Set Point Grouping for 3D Instance Segmentation." Proceedings of the IEEE/CVF Conference on \
    Computer Vision and Pattern recognition. 2020. <https://doi.org/10.1109/CVPR42600.2020.00492>`__. As proposed in the
    paper, the head is trained using a combined loss function consisting of a regression loss term and a direction loss
    term. To generate instance proposals, the offset vectors are added to the original point positions and the shifted
    points are clustered using a region-growing algorithm that clusters neighboring points using a radius search.

    Args:
        input_channels: Number of feature channels that the head receives as input.
        cluster_k: Maximum number of neighbors to consider in the radius search of the region growing approach to
            generate the instance proposals. Defaults to 200.
        cluster_radius: Radius of the neighborhoods to use region growing approach to generate the instance proposals.
            Defaults to 0.3 m.
        min_cluster_size: Minimum number of points that each instance proposal should have. Defaults to 10. Instance
            proposals with less points are discarded and assigned :code:`invalid_instance_id`.
        hidden_layers: Number of hidden layers that the head should have. Defaults to 1.
        ignore_class_ids: Semantic class IDs of classes to be ignored during instance segmentation.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        offset_dim: Number of dimensions that the predicted offset vectors should have. Defaults to 3.
        loss_norm: Order of the p-norm to be used in the regression loss. Defaults to 1.
        loss_weight: Relative weight that the loss of the classification head should receive compared to other heads
            when training multi-head models. Defaults to 1.
        direction_loss_weight: Relative weight that the direction loss should receive compared to the regression loss.
    """

    def __init__(
        self,
        input_channels: int,
        cluster_k: int = 200,
        cluster_radius: float = 0.3,
        min_cluster_size: int = 10,
        hidden_layers: int = 1,
        ignore_class_ids: Optional[List[int]] = None,
        invalid_instance_id: int = -1,
        offset_dim: int = 3,
        loss_norm: int = 1,
        loss_weight: float = 1.0,
        direction_loss_weight: float = 1.0,
    ):

        super().__init__(
            [input_channels, *[input_channels] * hidden_layers, offset_dim],
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        self._offset_dim = offset_dim

        self._cluster_k = cluster_k
        self._cluster_radius = cluster_radius
        self._min_cluster_size = min_cluster_size

        self._ignore_class_ids = torch.tensor(ignore_class_ids, dtype=torch.long)
        self._invalid_instance_id = invalid_instance_id

        self._regression_loss = OffsetRegressionLoss(p=loss_norm)
        self._direction_loss = OffsetDirectionLoss()
        self._direction_loss_weight = direction_loss_weight
        self._loss_weight = loss_weight

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the combined loss consisting of a regression and a direction loss term.

        Args:
            prediction: The prediction tensor, i.e., the predicted offset vectors pointing towards the instance centers.
            target: The target tensor, i.e., the target offset vectors pointing towards the instance centers.

        Returns:
            Loss value.

        Shape:
            - | :attr:`prediction`: :math:`(N, D)`
            - | :attr:`target`: :math:`(N, D)`
            - | Output: Scalar.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`D = \text{ number of offset dimensions}`
        """

        mask = target == self._invalid_instance_id
        if self._ignore_class_ids is not None:
            mask = torch.logical_or(mask, torch.isin(target, self._ignore_class_ids, invert=True))

        regression_loss = self._regression_loss(prediction, target, mask=mask)
        direction_loss = self._direction_loss_weight * self._direction_loss(prediction, target, mask=mask)
        return self._loss_weight * (regression_loss + direction_loss)

    def get_instance_proposals(
        self,
        coords: torch.Tensor,
        offsets: torch.Tensor,
        batch_indices: torch.Tensor,
        semantic_segmentation_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Generates instance proposals using a region growing algorithm.

        Args:
            coords: The original point positions.
            offsets: Offset vectors predicted for each point.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            semantic_segmentation_labels: Semantic segmentation labels predicted for each point. Defaults to
                :code:`None`.

        Returns:
            Tuple of two tensors. The first is contains the instance proposals where each proposal is represented by the
            indices of the points belonging to the respective instance. The second tensor contains the number of points
            belonging to each instance.

        Shape:
            - | :attr:`coords`: :math:`(N, 3)`
            - | :attr:`offsets`: :math:`(N, D)`
            - | :attr:`semantic_segmentation_labels`: :math:`(N)`
            - | Output: The first tensor has shape :math:`(N_1 + ... + N_I)` and the second has shape :math:`(I)`.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`D = \text{ number of offset dimensions}`
              | :math:`I = \text{ number of instances}`
              | :math:`N_i = \text{ number of points belonging to the i-th instance}`
        """

        instance_proposals = region_growing(
            coords[:, : self._offset_dim] + offsets,
            batch_indices,
            labels=semantic_segmentation_labels,
            ignore_labels=self._ignore_class_ids,
            radius=self._cluster_radius,
            k=self._cluster_k,
            min_cluster_size=self._min_cluster_size,
        )

        instance_proposal_sizes = torch.tensor(
            [len(proposal) for proposal in instance_proposals], device=coords.device, dtype=torch.long
        )

        return torch.concatenate(instance_proposals), instance_proposal_sizes
