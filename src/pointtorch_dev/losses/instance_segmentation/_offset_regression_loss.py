"""Regression loss function for offset vectors in instance segmentation tasks."""

__all__ = ["OffsetRegressionLoss"]

from typing import Literal, Optional

import torch

from ._instance_segmentation_loss import InstanceSegmentationLoss


class OffsetRegressionLoss(InstanceSegmentationLoss):
    """
    Regression loss for training offset vectors in instance segmentation tasks as proposed in `Jiang, Li, et al. \
    "Pointgroup: Dual-Set Point Grouping for 3D Instance Segmentation." Proceedings of the IEEE/CVF Conference on \
    Computer Vision and Pattern recognition. 2020. <https://doi.org/10.1109/CVPR42600.2020.00492>`__. Variations of
    this loss function are used in `Henrich, Jonathan, et al. "TreeLearn: A Comprehensive Deep Learning \
    Method for Segmenting Individual Trees from Forest Point Clouds." arXiv preprint arXiv:2309.08471 (2023). \
    <https://arxiv.org/abs/2309.08471>`__

    Args:
        p: The order of norm to use in the loss function.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed. Defaults to `"mean"`.
    """

    def __init__(self, p: int, reduction: Literal["mean", "sum", "none"] = "mean"):
        super().__init__(reduction=reduction)
        self._p = p

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""
        Computes the regression loss.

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
              | :math:`N` = number of offset dimensions
        """

        if mask is not None and mask.sum() == 0 or len(prediction) == 0:
            return torch.tensor(
                0.0, device=prediction.device, dtype=prediction.dtype, requires_grad=prediction.requires_grad
            )

        if mask is not None:
            prediction = prediction[mask]
            target = target[mask]

        norm = (prediction - target).norm(self._p, dim=-1)

        return self._reduce_loss(norm)
