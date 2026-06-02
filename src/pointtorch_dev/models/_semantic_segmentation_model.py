"""Semantic segmentation model."""

__all__ = ["SemanticSegmentationModel"]


from dataclasses import asdict
from typing import cast, Dict, List, Literal, Optional, Tuple, Union

import numpy.typing as npt
import torch

from pointtorch_dev.config import CoarseSemanticSegmentationHeadConfig, SemanticSegmentationHeadConfig
from pointtorch_dev.config.backbone_models import BackboneModelConfig

from .heads import ClassificationHead, CoarseClassificationHead
from ._base_model import BaseModel
from ._semantic_segmentation_mixin import SemanticSegmentationMixin


class SemanticSegmentationModel(BaseModel, SemanticSegmentationMixin):
    """
    Semantic segmentation model.

    Args:
        backbone_model: Configuration of the backbone model.
        class_distribution: Array containing the number of points for each class.
        epochs: Number of training epochs.
        id_to_class: Mapping from numeric semantic class IDs to class names.
        task: Task for which to train the model. This model only supports :code:`"semantic_segmentation"`.
        semantic_segmentation_head: Configuration of the semantic segmentation model head.
        coarse_semantic_segmentation_heads: Configurations of the coarse semantic segmentation model heads. Defaults to
            :code:`None`, which means that no such model heads are used.
        allow_partial_labels: Whether datasets for which only some classes are compatible with a segmentation head
            should be partially included in its loss computation. Defaults to :code:`True`. Only relevant when training
            with heterogenously labeled data.
        include_buffer_in_loss: Whether points in the buffer area of a tile should be included in the loss computation.
            Defaults to :code:`True`.
        labeling_types: Mapping of dataset IDs to semantic labeling types for heterogeneous-label training. Defaults to
            :code:`None`.
        class_distribution_per_labeling_type: Per-labeling-type semantic class distributions for heterogeneous-label
            training. Defaults to :code:`None`.
        class_aggregation_per_labeling_type: Per-labeling-type class aggregations for heterogeneous-label training.
            Defaults to :code:`None`.
        class_to_id_per_labeling_type: Per-labeling-type class-to-ID mappings for heterogeneous-label training. Defaults
            to :code:`None`.
        unlabeled_class_id: A target value that is ignored in the semantic segmentation loss and metric computation.

    For additional keyword arguments, see the documentation of :code:`pointtorch_dev.models.BaseModel`.
    """

    supported_tasks = ["semantic_segmentation"]

    def __init__(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        backbone_model: BackboneModelConfig,
        class_distribution: npt.NDArray,
        epochs: int,
        id_to_class: Dict[int, str],
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        *,
        semantic_segmentation_head: Optional[SemanticSegmentationHeadConfig] = None,
        coarse_semantic_segmentation_heads: Optional[List[CoarseSemanticSegmentationHeadConfig]] = None,
        allow_partial_labels: bool = True,  # pylint: disable=unused-argument
        include_buffer_in_loss: bool = True,
        labeling_types: Optional[Dict[str, str]] = None,
        class_distribution_per_labeling_type: Optional[Dict[str, npt.NDArray]] = None,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        unlabeled_class_id: Optional[int] = -1,
        **kwargs,
    ):
        super().__init__(backbone_model, epochs, task, **kwargs)

        self.save_hyperparameters(
            ignore=["input_files", "save_input_dir", "save_intermediate_results_dir", "labeling_types"]
        )

        self._id_to_class = id_to_class
        self._class_to_id = self.class_to_id(id_to_class)
        self._num_classes = len(id_to_class)
        self._class_distribution = class_distribution
        self._include_buffer_in_loss = include_buffer_in_loss
        self._labeling_types = labeling_types

        if semantic_segmentation_head is None:
            semantic_segmentation_head = SemanticSegmentationHeadConfig()

        self.semantic_seg_head = ClassificationHead(
            input_channels=self.backbone_model.output_channels(),
            class_to_id=self._class_to_id,
            class_distribution=class_distribution,
            allow_partial_labels=allow_partial_labels,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=unlabeled_class_id,
            **asdict(semantic_segmentation_head),
        )

        self.coarse_semantic_seg_heads = torch.nn.ModuleDict()
        coarse_id_to_class: Optional[Dict[str, Dict[int, str]]] = None

        if coarse_semantic_segmentation_heads is not None:
            coarse_id_to_class = {}
            for head_config in coarse_semantic_segmentation_heads:
                head_config_dict = asdict(head_config)
                head_name = head_config_dict.pop("name")
                coarse_head = CoarseClassificationHead(
                    self._num_classes,
                    class_to_id=self._class_to_id,
                    class_distribution=class_distribution,
                    allow_partial_labels=allow_partial_labels,
                    class_distribution_per_labeling_type=class_distribution_per_labeling_type,
                    class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                    class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                    unlabeled_class_id=unlabeled_class_id,
                    **head_config_dict,
                )
                self.coarse_semantic_seg_heads[head_name] = coarse_head
                coarse_id_to_class[head_name] = coarse_head.id_to_class()

        for state_config in self.semantic_segmentation_state(list(self.coarse_semantic_seg_heads.keys())):
            self.add_state_array(**state_config)

        for metric_config in self.semantic_segmentation_metrics(
            id_to_class, coarse_id_to_class=coarse_id_to_class, unlabeled_class_id=unlabeled_class_id
        ):
            self.add_metric(**metric_config)

        for output_column_config in self.semantic_segmentation_output_columns(
            list(self.coarse_semantic_seg_heads.keys())
        ):
            self.add_output_column(**output_column_config)

    def forward(  # pylint: disable=too-many-positional-arguments
        self,
        points: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        batch: Dict[str, Union[List[str], torch.Tensor]],
        buffer_mask: Optional[torch.Tensor],  # pylint: disable=unused-argument
    ) -> Dict[str, torch.Tensor]:
        r"""
        Forward pass of the model.

        Args:
            points: Model input points (xyz-coordinates and, optionally, additional per-point features)
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            buffer_mask: Boolean mask indicating which points are located in the buffer area of the input point clouds.
                Only provided if a buffer region exists.

        Returns: A dictionary containing the model predictions with the following keys:
            - :code:`"semantic_segmentation"`: Semantic segmentation logits
            - :code:`"semantic_segmentation_target"`: Remapped semantic segmentation labels, if heterogenous labels are
              provided in :code:`batch`.
            - :code:`"semantic_segmentation_<head_name>"`: Coarse semantic segmentation logits for each
              configured coarse head.
            - :code:`"semantic_segmentation_<head_name>_target"`: Coarse semantic segmentation target labels for
              each configured coarse head, if labels are provided in :code:`batch`.

        Shape:
            - :attr:`points`: :math:`(N, D)`
            - :attr:`batch_indices`: :math:`(N)`
            - :attr:`point_cloud_sizes`: :math:`(B)`
            - Output:
                - :code:`semantic_segmentation`: :math:`(N, C)`
                - :code:`semantic_segmentation_target`: :math:`(N)`
                - :code:`coarse_semantic_segmentation_<head_name>`: :math:`(N, C_i)`
                - :code:`coarse_semantic_segmentation_<head_name>_target`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
            | :math:`D` = number of input feature channels
            | :math:`B` = batch size
            | :math:`C` = number of semantic classes
            | :math:`C_i` = number of coarse semantic classes predicted by the i-th coarse head
        """

        backbone_features = self.backbone_model(points, batch_indices, point_cloud_sizes)
        semantic_logits = self.semantic_seg_head(backbone_features)

        output = {"semantic_segmentation": semantic_logits}
        labeling_types = self._labeling_types_for_batch(batch, labeling_types=self._labeling_types)

        if "semantic_segmentation_target" in batch and self._labeling_types is not None:
            output["semantic_segmentation_target"] = self.semantic_seg_head.remap_target(
                cast(torch.Tensor, batch["semantic_segmentation_target"]),
                batch_indices,
                labeling_types=labeling_types,
            )

        for head_name, coarse_head in self.coarse_semantic_seg_heads.items():
            output[f"semantic_segmentation_{head_name}"] = coarse_head(semantic_logits)

            if "semantic_segmentation_target" in batch:
                output[f"semantic_segmentation_{head_name}_target"] = cast(
                    CoarseClassificationHead, coarse_head
                ).remap_target(
                    cast(torch.Tensor, batch["semantic_segmentation_target"]),
                    batch_indices=batch_indices,
                    labeling_types=labeling_types,
                )

        return output

    def compute_loss(
        self,
        batch: Dict[str, Union[torch.Tensor, List[str]]],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Computes the loss.

        Args:
            batch: A dictionary containing the ground-truth information and the outputs of the forward method for the
                current batch.

        Returns: Tuple with the following elements:
            - :code:`loss`: Scalar loss value.
            - :code:`loss_dict`: A dictionary containing the losses of the individual model heads with the key
              :code:`"semantic_segmentation"` and, optionally, one key
              :code:`"semantic_segmentation_<head_name>"` per coarse semantic segmentation head.
        """

        device = cast(torch.Tensor, batch["points"]).device
        loss = torch.tensor(0.0, device=device, dtype=torch.float)
        loss_dict: Dict[str, torch.Tensor] = {}

        if not self._include_buffer_in_loss and "is_in_buffer" in batch:
            center_indices = torch.nonzero(
                cast(torch.Tensor, torch.logical_not(cast(torch.Tensor, batch["is_in_buffer"])))
            ).view(-1)

            batch = batch.copy()
            keys_to_filter = ["semantic_segmentation", "semantic_segmentation_target"]
            for head_name in self.coarse_semantic_seg_heads:
                keys_to_filter.extend(
                    [f"semantic_segmentation_{head_name}", f"semantic_segmentation_{head_name}_target"]
                )

            for key in keys_to_filter:
                if key in batch:
                    batch[key] = cast(torch.Tensor, batch[key][center_indices])

        local_loss = self.semantic_seg_head.compute_loss(
            cast(torch.Tensor, batch["semantic_segmentation"]),
            cast(torch.Tensor, batch["semantic_segmentation_target"]),
        )
        loss += local_loss
        loss_dict["semantic_segmentation"] = local_loss

        for head_name, coarse_head in self.coarse_semantic_seg_heads.items():
            local_loss = cast(CoarseClassificationHead, coarse_head).compute_loss(
                cast(torch.Tensor, batch[f"semantic_segmentation_{head_name}"]),
                cast(torch.Tensor, batch[f"semantic_segmentation_{head_name}_target"]),
            )
            loss += local_loss
            loss_dict[f"semantic_segmentation_{head_name}"] = local_loss

        return loss, loss_dict

    def postprocess_predictions(
        self, batch: Dict[str, Union[List[str], torch.Tensor]], batch_idx: int, dataloader_idx: int = 0
    ) -> Dict[str, Union[List[str], torch.Tensor]]:
        """
        A hook that is called during validation, testing, and prediction steps after calling the :code:`forward` and
        :code:`compute_loss`.

        Applies argmax to the segmentation logits and computes remapped targets for metric computation, including the
        targets of the configured coarse semantic segmentation heads.

        Args:
            batch: A dictionary containing the ground-truth information and the outputs of the forward method for the
                current batch (modified in place).
            batch_idx: Index of the input batch within the dataset.
            dataloader_idx: Index of the dataloader. During validation or sanity checking, index 0 is expected to
                correspond to the training set and index 1 to the validation set if :code:`compute_train_metrics` is
                :code:`True`. Otherwise, it is expected that there is only one dataloader.

        Returns:
            Updated batch dictionary with key :code:`"semantic_segmentation"` updated and, optionally, remapped coarse
            semantic segmentation targets for metric computation.
        """
        labeling_types = self._labeling_types_for_batch(batch, labeling_types=self._labeling_types)

        batch["semantic_segmentation"] = torch.argmax(cast(torch.Tensor, batch["semantic_segmentation"]), dim=-1).to(
            torch.long
        )
        semantic_target_not_selected = cast(
            Optional[torch.Tensor], batch.get("semantic_segmentation_target_not_selected")
        )
        if semantic_target_not_selected is not None:
            batch["semantic_segmentation_target_not_selected"] = self.semantic_seg_head.remap_target(
                semantic_target_not_selected,
                cast(torch.Tensor, batch["batch_indices_not_selected"]),
                labeling_types,
            )

        for head_name, coarse_head in self.coarse_semantic_seg_heads.items():
            batch[f"semantic_segmentation_{head_name}"] = torch.argmax(
                cast(torch.Tensor, batch[f"semantic_segmentation_{head_name}"]), dim=-1
            ).to(torch.long)
            if semantic_target_not_selected is not None:
                batch[f"semantic_segmentation_{head_name}_target_not_selected"] = cast(
                    CoarseClassificationHead, coarse_head
                ).remap_target(
                    semantic_target_not_selected,
                    cast(torch.Tensor, batch["batch_indices_not_selected"]),
                    labeling_types,
                )

        return batch
