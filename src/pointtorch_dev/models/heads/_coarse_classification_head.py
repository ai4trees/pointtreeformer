"""Coarse classification head that predicts classification score for aggregated classes."""

__all__ = ["CoarseClassificationHead"]


from functools import partial
from typing import Dict, List, Literal, Optional

import numpy.typing as npt
import torch
from torch_scatter import scatter_sum  # type: ignore[attr-defined]

from pointtorch_dev.losses.semantic_segmentation import (
    CrossEntropyLoss,
    FocalLoss,
    JaccardLoss,
    loss_class_weights,
    SemanticSegmentationLoss,
)
from pointtorch_dev.models.blocks import PointMLP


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
        hidden_layers: Number of hidden layers that the head should have. Defaults to 1.
        class_distribution: Array containing the number of points for each non-aggregated class. Defaults to
            :code:`None`. Must not be :code:`None`, when :code:`loss_class_weight` is set to a value other than
            :code:`unweighted`.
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
            | :math:`C = \text{ number of non-aggregated classes}`
    """

    def __init__(  # pylint: disable=too-many-locals
        self,
        input_channels: int,
        classes_to_aggregate: Dict[str, List[str]],
        class_to_id: Dict[str, int],
        *,
        hidden_layers: int = 1,
        class_distribution: Optional[npt.NDArray] = None,
        invalid_class_id: Optional[int] = None,
        label_smoothing: float = 0.0,
        loss: Literal["focal", "jaccard", "cross_entropy"] = "cross_entropy",
        loss_exponent: float = 1.0,
        loss_weight: float = 1.0,
        loss_class_weight: Literal["unweighted", "square_root", "linear"] = "unweighted",
        sampling_class_weight: Literal["unweighted", "linear", "square_root"] = "square_root",
    ):

        num_coarse_classes = len(classes_to_aggregate)

        super().__init__(
            [input_channels, *[input_channels] * hidden_layers, num_coarse_classes],
            norm_fn=partial(torch.nn.LayerNorm, eps=1e-4),  # type: ignore[arg-type]
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        self.class_remapping: torch.Tensor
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

        class_weight = None
        if loss_class_weight != "unweighted":
            if class_distribution is None:
                raise ValueError(f"Class distribution must be specified for {loss_class_weight} class weighting.")
            if len(class_distribution) != len(class_to_id):
                raise ValueError("Length of class distribution must be equal to the number of classes.")

            coarse_class_distribution = scatter_sum(torch.from_numpy(class_distribution), self.class_remapping, dim=-1)

            class_weight = loss_class_weights(
                loss_class_weight, coarse_class_distribution.numpy(), sampling_weight=sampling_class_weight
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
                ignore_index=invalid_class_id, label_smoothing=label_smoothing, weight=class_weight
            )
        self._loss_weight = loss_weight

    def id_to_class(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names.
        """

        return self._class_map

    def class_to_id(self) -> Dict[str, int]:
        """
        Returns:
            Mapping of class names to numeric class IDs.
        """

        return {class_name: class_id for class_id, class_name in self.id_to_class().items()}

    def compute_loss(self, prediction: torch.Tensor, coarse_target: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the classification loss.

        Args:
            prediction: The prediction tensor. Each element is expected to be a raw logit value.
            coarse_target: The target tensor, where each element is a class index of integer type (label encoding).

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
