"""Direction loss function for offset vectors in instance segmentation tasks."""

__all__ = ["OffsetDirectionLoss"]

from typing import Literal, Optional

import torch

from ._instance_segmentation_loss import InstanceSegmentationLoss


class OffsetDirectionLoss(InstanceSegmentationLoss):
    """
    Direction loss for training offset vectors in instance segmentation tasks as proposed in `Jiang, Li, et al. \
    "Pointgroup: Dual-Set Point Grouping for 3D Instance Segmentation." Proceedings of the IEEE/CVF Conference on \
    Computer Vision and Pattern recognition. 2020. <https://doi.org/10.1109/CVPR42600.2020.00492>`__.

    Args:
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed. Defaults to `"mean"`.
    """

    def __init__(self, epsilon: float = 1e-8, reduction: Literal["mean", "sum", "none"] = "mean"):
        super().__init__(reduction=reduction)
        self._epsilon = epsilon

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""
        Computes the directional offset loss.

        Args:
            prediction: The prediction tensor, i.e., the predicted offset vectors pointing towards the instance centers.
            target: The target tensor, i.e., the target offset vectors pointing towards the instance centers.
            mask: Boolean mask indicating which points to include in the loss computation.

        Returns:
            Loss value.

        Shape:
            - :attr:`prediction`: :math:`(N, D)`
            - :attr:`target`: :math:`(N, D)`
            - :attr:`mask`: :math:`(N)`
            - Output: :math:`(N)` if :attr:`self.reduction` is `"none"`. Otherwise, scalar.

              | where
              |
              | :math:`N` = number of points
              | :math:`D` = number of offset dimensions
        """

        if mask is not None and mask.sum() == 0 or len(prediction) == 0:
            return torch.tensor(
                -1.0, device=prediction.device, dtype=prediction.dtype, requires_grad=prediction.requires_grad
            )

        if mask is not None:
            prediction = prediction[mask]
            target = target[mask]

        target_norm = torch.norm(target, p=2, dim=-1, keepdim=True)
        target = target / (target_norm + self._epsilon)
        prediction_norm = torch.norm(prediction, p=2, dim=1, keepdim=True)
        prediction = prediction / (prediction_norm + self._epsilon)
        direction_difference = -(target * prediction).sum(-1)

        return self._reduce_loss(direction_difference)
