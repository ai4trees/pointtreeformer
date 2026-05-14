"""Coarse classification head that predicts classification score for aggregated classes."""

__all__ = ["CoarseClassificationHead"]


from functools import partial
from typing import cast, Dict, List, Literal, Optional

import numpy.typing as npt
import torch

from pointtorch_dev.losses.semantic_segmentation import (
    CrossEntropyLoss,
    FocalLoss,
    JaccardLoss,
    loss_class_weights,
    SemanticSegmentationLoss,
)
from pointtorch_dev.models.blocks import PointMLP
from pointtorch_dev.transforms import RemapClasses


class CoarseClassificationHead(PointMLP):
    r"""
    Coarse classification head that predicts classification score for aggregated classes.

    Args:
        input_channels: Number of feature channels that the head receives as input.
        classes_to_aggregate: Mapping that defines the aggregated classes to be predicted by the classification head.
            The keys of the dictionary are the names of the coarse classes to be predicted and the values are lists of
            the original detailed class names to be aggregated to a class.
        class_to_id: Mapping from detailed class names to numeric class IDs.
        allow_partial_labels: If the dataset contains heterogenous labels, this parameter defines how datasets are
            handled for which only some classes are compatible with the set of classes used by this head. If set to
            :code:`True`, only incompatible classes are masked. If set to :code:`False`, the labels for a given point
            cloud are completely masked if the labeling type includes any incompatible class. Defaults to :code:`True`.
        class_aggregation_per_labeling_type: If the dataset contains heterogenous labels, where point clouds are labeled
            with different granularities, this dictionary must be provided. It maps the ID of each labeling type to the
            corresponding class aggregation. Each class aggregation is represented as a dictionary that maps the names
            of the aggregated classes to lists of the original, detailed class names. Defaults to :code:`None`.
        class_distribution: Array containing the expected number of points for each detailed class across the samples
            the model is trained on. The class distribution could correspond to the distribution of the model inputs and
            if the sampling of the model inputs involves any over- or undersampling the class distribution should
            reflect this. Defaults to :code:`None`. Must not be :code:`None`, when :code:`loss_class_weight` is set to a
            value other than :code:`unweighted`.
        class_distribution_per_labeling_type: If the dataset contains heterogeneous labels, this dictionary may be
            specified to provide the expected number of points for each class in each labeling type. If given, these
            distributions are remapped to the full target label space before computing loss weights. As
            :code:`class_distribution`, it should represent the actual distribution of the model inputs.
        class_to_id_per_labeling_type: If the dataset contains heterogenous labels, where point clouds are labeled with
            different granularities, this dictionary must be specified. It maps the ID of each labeling type to the
            corresponding mapping from class names to numeric class IDs. Defaults to :code:`None`.
        hidden_layers: Number of hidden layers that the head should have. Defaults to 1.
        label_smoothing: Amount of label smoothing to apply in the loss computation. Defaults to 0.
        loss: Loss function to be used to train the classification head: `"cross_entropy"` | `"focal"` | `"jaccard"`.
            Defaults to `"cross_entropy"`.
        loss_exponent: Power term if the Jaccard loss is used or :math:`\gamma` term if the Focal loss is used. Ignored
            if the cross-entropy loss is used.
        loss_weight: Relative weight that the loss of the classification head should receive compared to other heads
            when training multi-head models. Defaults to 1.
        loss_class_weight: Weighting scheme for computing the weight of each class in the loss based on its frequency:
            :code:`"unweighted"` | :code:`"square_root"` | :code:`"linear"`. Defaults to :code:`unweighted`.
        unlabeled_class_id: Specifies a target value that is ignored in the loss computation and does not contribute to
            the input gradient. Must be provided if heterogeneous labels are used. Defaults to :code:`None`.

    Raises:
        ValueError: If :code:`class_aggregation_per_labeling_type` is not :code:`None` but
            :code:`class_to_id_per_labeling_type` is :code:`None`, or vice-versa.
        ValueError: If :code:`unlabeled_class_id` is :code:`None` while heterogeneous labels are configured.
        ValueError: If :code:`loss_class_weight` is not :code:`"unweighted"` and neither
            :code:`class_distribution` nor :code:`class_distribution_per_labeling_type` is provided.
        ValueError: If :code:`class_distribution` is provided and its length is inconsistent with
            :code:`class_to_id`.
        ValueError: If :code:`classes_to_aggregate`, :code:`class_aggregation_per_labeling_type`, or
            :code:`class_to_id_per_labeling_type` are invalid.

    Shape:
        - | :attr:`class_distribution`: :math:`(C_d)`
        - | :attr:`class_distribution_per_labeling_type[labeling_type]`: :math:`(C_l)`
          |
          | where
          |
          | :math:`C_d` = number of detailed classes
          | :math:`C_l` = number of classes for a given labeling type
    """

    def __init__(  # pylint: disable=too-many-locals, too-many-arguments
        self,
        input_channels: int,
        classes_to_aggregate: Dict[str, List[str]],
        class_to_id: Dict[str, int],
        *,
        allow_partial_labels: bool = True,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_distribution: Optional[npt.NDArray] = None,
        class_distribution_per_labeling_type: Optional[Dict[str, npt.NDArray]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        hidden_layers: int = 1,
        label_smoothing: float = 0.0,
        loss: Literal["focal", "jaccard", "cross_entropy"] = "cross_entropy",
        loss_exponent: float = 1.0,
        loss_weight: float = 1.0,
        loss_class_weight: Literal["unweighted", "square_root", "linear"] = "unweighted",
        unlabeled_class_id: Optional[int] = None,
    ):
        num_coarse_classes = len(classes_to_aggregate)

        super().__init__(
            [input_channels, *[input_channels] * hidden_layers, num_coarse_classes],
            norm_fn=partial(torch.nn.LayerNorm, eps=1e-4),  # type: ignore[arg-type]
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        self._allow_partial_labels = allow_partial_labels
        self._class_to_id = class_to_id
        self._classes_to_aggregate = classes_to_aggregate

        if (class_aggregation_per_labeling_type is None) != (class_to_id_per_labeling_type is None):
            raise ValueError(
                "class_aggregation_per_labeling_type and class_to_id_per_labeling_type must be provided together."
            )

        if unlabeled_class_id is None and (
            class_aggregation_per_labeling_type is not None or class_to_id_per_labeling_type is not None
        ):
            raise ValueError("An unlabeled class ID must be specified when using heterogenous labels.")

        if unlabeled_class_id is None:
            unlabeled_class_id = -1

        self._remap_classes_transform = RemapClasses(
            class_to_id,
            classes_to_aggregate=classes_to_aggregate,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=unlabeled_class_id,
        )

        class_weight = None
        if loss_class_weight != "unweighted":
            if class_distribution is None and class_distribution_per_labeling_type is None:
                raise ValueError(f"Class distribution must be specified for {loss_class_weight} class weighting.")
            if class_distribution is not None and len(class_distribution) != len(class_to_id):
                raise ValueError("Length of class distribution must be equal to the number of classes.")

            if class_distribution_per_labeling_type is None:
                coarse_class_distribution = self._remap_classes_transform.aggregate_class_distributions(
                    {"full": cast(npt.NDArray, class_distribution)},
                )
            else:
                coarse_class_distribution = self._remap_classes_transform.aggregate_class_distributions(
                    class_distribution_per_labeling_type,
                    allow_partial_labels=allow_partial_labels,
                )

            class_weight = loss_class_weights(
                loss_class_weight, coarse_class_distribution, sampling_weight="unweighted"
            )

        self._loss: SemanticSegmentationLoss
        if loss == "focal":
            self._loss = FocalLoss(
                gamma=loss_exponent,
                ignore_index=unlabeled_class_id,
                label_smoothing=label_smoothing,
                weight=class_weight,
            )
        elif loss == "jaccard":
            self._loss = JaccardLoss(
                ignore_index=unlabeled_class_id,
                label_smoothing=label_smoothing,
                power=loss_exponent,
                weight=class_weight,
            )
        else:
            self._loss = CrossEntropyLoss(
                ignore_index=unlabeled_class_id, label_smoothing=label_smoothing, weight=class_weight
            )
        self._loss_weight = loss_weight

    def id_to_class(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names.
        """

        return self._remap_classes_transform.id_to_class()

    def class_to_id(self) -> Dict[str, int]:
        """
        Returns:
            Mapping of class names to numeric class IDs.
        """

        return self._remap_classes_transform.class_to_id()

    def remap_target(
        self,
        target: torch.Tensor,
        batch_indices: torch.Tensor,
        labeling_types: Optional[List[str]] = None,
    ) -> torch.Tensor:
        r"""
        Remaps detailed semantic labels to the coarse label space predicted by this head. Labels that cannot be remapped
        are set to the head's unlabeled class ID and are ignored by the loss.

        Args:
            target: Target tensor to remap.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            labeling_types: Type of semantic labels provided in each batch item. Must not be :code:`None` if
                heterogenous labels are used.

        Returns:
            Remapped target tensor.

        Shape:
            - | :code:`target`: :math:`(N)`
            - | :code:`batch_indices`: :math:`(N)`
            - | :code:`labeling_types`: :math:`(B)`
            - | Output: :math:`(N)`.
              |
              | where
              |
              | :math:`N` = number of points
              | :math:`B` = batch size
        """

        return cast(
            torch.Tensor,
            self._remap_classes_transform(
                target,
                labeling_types=labeling_types,
                batch_indices=batch_indices,
                allow_partial_labels=self._allow_partial_labels,
            ),
        )

    def compute_loss(self, prediction: torch.Tensor, coarse_target: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the classification loss.

        Args:
            prediction: The prediction tensor. Each element is expected to be a raw logit value.
            coarse_target: The target tensor, where each element is a class index of integer type (label encoding).

        Returns:
            Loss value.

        Shape:
            - | :code:`prediction`: :math:`(N, C)`
            - | :code:`target`: :math:`(N)`
            - | Output: Scalar.
              |
              | where
              |
              | :math:`N` = number of points
              | :math:`C` = number of classes
        """

        return self._loss_weight * self._loss(prediction, coarse_target)
