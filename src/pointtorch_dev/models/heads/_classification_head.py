""" Classification head. """

__all__ = ["ClassificationHead"]

from typing import Literal

import torch

from pointtorch_dev.losses.semantic_segmentation import (
    CrossEntropyLoss,
    FocalLoss,
    JaccardLoss,
    SemanticSegmentationLoss,
)
from .._point_mlp import PointMLP


class ClassificationHead(PointMLP):
    r"""
    Classification head.

    Args:
        input_channels: Number of feature channels that the head receives as input.
        num_classes: Number of classes to predict.
        hidden_layers: Number of hidden layers that the head should have. Defaults to 0.
        label_smoothing: Amount of label smoothing to apply in the loss computation. Defaults to 0.
        loss: Loss function to be used to train the classification head: `"cross_entropy"` | `"focal"` | `"jaccard"`.
            Defaults to `"cross_entropy"`.
        loss_exponent: Power term if the Jaccard loss is used or :math:`\gamma` term if the Focal loss is used. Ignored
            if the cross-entropy loss is used.
        loss_weight: Relative weight that the loss of the classification head should receive compared to other heads
            when training multi-head models. Defaults to 1.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        *,
        hidden_layers: int = 0,
        label_smoothing: float = 0.0,
        loss: Literal["cross_entropy", "focal", "jaccard"] = "cross_entropy",
        loss_exponent: float = 1.0,
        loss_weight: float = 1.0,
    ):

        super().__init__(
            channels=[input_channels, *[input_channels] * hidden_layers, num_classes],
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        self._loss: SemanticSegmentationLoss
        if loss == "focal":
            self._loss = FocalLoss(gamma=loss_exponent, label_smoothing=label_smoothing)
        elif loss == "jaccard":
            self._loss = JaccardLoss(label_smoothing=label_smoothing, power=loss_exponent)
        else:
            self._loss = CrossEntropyLoss(label_smoothing=label_smoothing)
        self._loss_weight = loss_weight

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the classification loss.

        Args:
            prediction: The prediction tensor. Each element is expected to be a raw logit value.
            target: The target tensor, where each element is a class index of integer type (label encoding).

        Returns:
            Loss value.

        Shape:
            - | :attr:`prediction`: :math:`(N, C)`
            - | :attr:`target`: :math:`(N)`
            - | Output: Scalar.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`C = \text{ number of classes}`
        """

        return self._loss_weight * self._loss(prediction, target)
