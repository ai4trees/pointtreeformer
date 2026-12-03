"""Instance segmentation head that predicts offset vectors towards the instance center."""

__all__ = ["InstanceOffsetHead"]

from functools import partial
from typing import Dict, List, Optional

import torch

from pointtorch_dev.losses.instance_segmentation import OffsetRegressionLoss, OffsetDirectionLoss
from pointtorch_dev.operations.torch import region_growing
from pointtorch_dev.models.blocks import PointMLP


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
        min_cluster_size: Minimum number of points that each instance proposal should have. Defaults to 50. Instance
            proposals with less points are discarded and assigned :code:`invalid_instance_id`.
        hidden_layers: Number of hidden layers that the head should have. Defaults to 1.
        ignore_class_ids: Semantic class IDs of classes to be ignored during instance segmentation.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        unlabeled_instance_id: A target value that is ignored in the instance segmentation loss and metric computation.
        offset_dim: Number of dimensions that the predicted offset vectors should have. Defaults to 3.
        loss_norm: Order of the p-norm to be used in the regression loss. Defaults to 1.
        loss_weight: Relative weight that the loss of the classification head should receive compared to other heads
            when training multi-head models. Defaults to 1.
        direction_loss_weight: Relative weight that the direction loss should receive compared to the regression loss.
    """

    def __init__(
        self,
        input_channels: int,
        *,
        class_to_id: Optional[Dict[str, int]] = None,
        cluster_k: int = 200,
        cluster_radius: float = 0.3,
        min_cluster_size: int = 50,
        hidden_layers: int = 1,
        ignore_classes: Optional[List[str]] = None,
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        offset_dim: int = 3,
        loss_norm: int = 1,
        loss_weight: float = 1.0,
        direction_loss_weight: float = 1.0,
    ):

        super().__init__(
            [input_channels, *[input_channels] * hidden_layers, offset_dim],
            norm_fn=partial(torch.nn.LayerNorm, eps=1e-4),  # type: ignore[arg-type]
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        self._offset_dim = offset_dim

        self._cluster_k = cluster_k
        self._cluster_radius = cluster_radius
        self._min_cluster_size = min_cluster_size

        if ignore_classes is not None:
            if class_to_id is None:
                raise ValueError("'class_to_id' must be set when 'ignore_class_ids' is not None.")
            ignore_class_ids = [class_to_id[class_name] for class_name in ignore_classes]
            self.register_buffer("ignore_class_ids", torch.tensor(ignore_class_ids, dtype=torch.long))
        else:
            self.register_buffer("ignore_class_ids", torch.empty((0,), dtype=torch.long))

        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id

        self._regression_loss = OffsetRegressionLoss(p=loss_norm)
        self._direction_loss = OffsetDirectionLoss()
        self._direction_loss_weight = direction_loss_weight
        self._loss_weight = loss_weight

    def compute_loss(self, prediction: torch.Tensor, offset_target: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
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

        mask = target != self._invalid_instance_id

        if self._unlabeled_instance_id is not None:
            mask = torch.logical_and(mask, target != self._unlabeled_instance_id)

        regression_loss = self._regression_loss(prediction, offset_target, mask=mask)
        direction_loss = self._direction_loss_weight * self._direction_loss(prediction, offset_target, mask=mask)

        return self._loss_weight * (regression_loss + direction_loss)

    def get_instance_proposals(  # pylint: disable=unused-argument
        self,
        coords: torch.Tensor,
        offsets: torch.Tensor,
        batch_indices: torch.Tensor,
        semantic_segmentation_labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> List[torch.Tensor]:
        r"""
        Generates instance proposals using a region growing algorithm.

        Args:
            coords: The original point positions.
            offsets: Offset vectors predicted for each point.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            semantic_segmentation_labels: Semantic segmentation labels predicted for each point. Defaults to
                :code:`None`.

        Returns:
            List of instance proposals where each proposal is represented by the indices of the points belonging to the
            respective instance.

        Shape:
            - | :attr:`coords`: :math:`(N, 3)`
            - | :attr:`offsets`: :math:`(N, D)`
            - | :attr:`semantic_segmentation_labels`: :math:`(N)`
            - | Output: The list of tensors has shape `(N_1, ..., N_I)`.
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
            ignore_labels=self.ignore_class_ids if len(self.ignore_class_ids) > 0 else None,  # type: ignore[arg-type]
            radius=self._cluster_radius,
            k=self._cluster_k,
            min_cluster_size=self._min_cluster_size,
        )

        return instance_proposals
