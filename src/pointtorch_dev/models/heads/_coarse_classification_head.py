""" Coarse classification head that predicts classification score for aggregated classes. """

__all__ = ["CoarseClassificationHead"]


from typing import Dict, List, Literal

import torch

from pointtorch_dev.losses.semantic_segmentation import (
    CrossEntropyLoss,
    FocalLoss,
    JaccardLoss,
    SemanticSegmentationLoss,
)
from .._point_mlp import PointMLP


class CoarseClassificationHead(PointMLP):
    r"""
    Coarse classification head that predicts classification score for aggregated classes.

    Args:
        input_channels: Number of feature channels that the head receives as input.
        classes_to_aggregate: Mapping that defines the aggregated classes to be predicted by the classification head.
            The keys of the dictionary are the names of the coarse classes to be predicted and the values are lists of
            the original class names to be aggregated to a class. Each original class name must be contained exactly
            once in the mapping.
        class_to_id: Mapping from class names to numeric class IDs.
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
        classes_to_aggregate: Dict[str, List[str]],
        class_to_id: Dict[str, int],
        *,
        hidden_layers: int = 0,
        label_smoothing: float = 0.0,
        loss: Literal["focal", "jaccard", "cross_entropy"] = "cross_entropy",
        loss_exponent: float = 1.0,
        loss_weight: float = 1.0,
    ):

        num_coarse_classes = len(classes_to_aggregate)

        super().__init__(
            [input_channels, *[input_channels] * hidden_layers, num_coarse_classes],
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        self.register_buffer("class_remapping", torch.full((len(class_to_id),), dtype=torch.long, fill_value=-1))
        self._class_map: Dict[int, str] = {}
        for class_idx, (aggregated_class_name, original_class_names) in enumerate(classes_to_aggregate.items()):
            self._class_map[class_idx] = aggregated_class_name
            for original_class_name in original_class_names:
                if original_class_name not in class_to_id:
                    raise ValueError(
                        f"The class '{original_class_name}' used in the config of the"
                        + "CoarseSegmentationHead does not exist."
                    )
                self.class_remapping[class_to_id[original_class_name]] = class_idx

        if (self.class_remapping == -1).any():
            raise ValueError("Some classes are missing in the class remapping.")

        self._loss: SemanticSegmentationLoss
        if loss == "focal":
            self._loss = FocalLoss(gamma=loss_exponent, label_smoothing=label_smoothing)
        elif loss == "jaccard":
            self._loss = JaccardLoss(label_smoothing=label_smoothing, power=loss_exponent)
        else:
            self._loss = CrossEntropyLoss(label_smoothing=label_smoothing)
        self._loss_weight = loss_weight

    def class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names.
        """

        return self._class_map

    def compute_loss(self, prediction: torch.Tensor, coarse_target: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the classification loss.

        Args:
            prediction: The prediction tensor. Each element is expected to be a raw logit value.
            target: The target tensor, where each element is a class index of integer type (label encoding). The target
                tensor is expected to contain the fine-grained class IDs and the aggregation is done internally.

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

        return self._loss_weight * self._loss(prediction, coarse_target)
