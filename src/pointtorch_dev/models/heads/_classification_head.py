"""Classification head."""

__all__ = ["ClassificationHead"]

from functools import partial
from typing import Literal, Optional

import numpy.typing as npt
import torch

from pointtorch_dev.losses.semantic_segmentation import (
    CrossEntropyLoss,
    FocalLoss,
    JaccardLoss,
    loss_class_weights,
    SemanticSegmentationLoss,
)
from pointtorch_dev.models.blocks._point_mlp import PointMLP


class ClassificationHead(PointMLP):
    r"""
    Classification head.

    Args:
        input_channels: Number of feature channels that the head receives as input.
        num_classes: Number of classes to predict.
        hidden_layers: Number of hidden layers that the head should have. Defaults to 1.
        class_distribution: Array containing the number of points for each class. Defaults to :code:`None`. Must not be
            :code:`None`, when :code:`loss_class_weight` is set to a value other than :code:`unweighted`.
        invalid_class_id: Specifies a target value that is ignored in the loss computation and does not contribute to
            the input gradient. Defaults to :code:`None`.
        label_smoothing: Amount of label smoothing to apply in the loss computation. Defaults to 0.
        loss: Loss function to be used to train the classification head: `"cross_entropy"` | `"focal"` | `"jaccard"`.
            Defaults to `"cross_entropy"`.
        loss_exponent: Power term if the Jaccard loss is used or :math:`\gamma` term if the Focal loss is used. Ignored
            if the cross-entropy loss is used.
        loss_weight: Relative weight that the loss of the classification head should receive compared to other heads
            when training multi-head models. Defaults to 1.
        loss_class_weight: Weighting scheme for computing the weight of each class in the loss based on its frequency:
            :code:`"unweighted"` | :code:`"square_root"` | :code:`"linear"`. Defaults to :code:`unweighted`.
        sampling_class_weight: Weighting scheme used for sampling of model inputs: :code:`"unweighted"` |
            :code:`"linear"` | :code:`"square_root"`. Defaults to :code:`square_root`.

    Raises:
        ValueError: If code:`class_distribution` is :code:`None` and :code:`loss_class_weight` is not
            :code:`unweighted` or if the length of :code:`class_distribution` is not equal to the number of classes.

    Shape:
        - | :attr:`class_distribution`: :math:`(C)`
            |
            | where
            |
            | :math:`C = \text{ number of classes}`
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        *,
        hidden_layers: int = 1,
        class_distribution: Optional[npt.NDArray] = None,
        invalid_class_id: Optional[int] = None,
        label_smoothing: float = 0.0,
        loss: Literal["cross_entropy", "focal", "jaccard"] = "cross_entropy",
        loss_exponent: float = 1.0,
        loss_weight: float = 1.0,
        loss_class_weight: Literal["unweighted", "square_root", "linear"] = "unweighted",
        sampling_class_weight: Literal["unweighted", "linear", "square_root"] = "square_root",
    ):

        super().__init__(
            channels=[input_channels, *[input_channels] * hidden_layers, num_classes],
            norm_fn=partial(torch.nn.LayerNorm, eps=1e-4),  # type: ignore[arg-type]
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        class_weight = None
        if loss_class_weight != "unweighted":
            if class_distribution is None:
                raise ValueError(f"Class distribution must be specified for {loss_class_weight} class weighting.")
            if len(class_distribution) != num_classes:
                raise ValueError("Length of class distribution must be equal to the number of classes.")

            class_weight = loss_class_weights(
                loss_class_weight, class_distribution, sampling_weight=sampling_class_weight
            )

        self._loss: SemanticSegmentationLoss
        if loss == "focal":
            self._loss = FocalLoss(
                gamma=loss_exponent, ignore_index=invalid_class_id, label_smoothing=label_smoothing, weight=class_weight
            )
        elif loss == "jaccard":
            self._loss = JaccardLoss(
                ignore_index=invalid_class_id, label_smoothing=label_smoothing, power=loss_exponent, weight=class_weight
            )
        else:
            self._loss = CrossEntropyLoss(
                ignore_index=invalid_class_id,
                label_smoothing=label_smoothing,
                weight=class_weight,
            )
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
