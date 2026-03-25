"""OneFormer3D model for panoptic segmentation."""  # pylint: disable=too-many-lines

__all__ = ["Oneformer3D"]

from dataclasses import asdict
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, cast

import numpy.typing as npt
import torch

from pointtorch_dev.config import (
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceSegmentationConfig,
    OneFormer3DHeadConfig,
)
from pointtorch_dev.config.backbone_models import BackboneModelConfig
from pointtorch_dev.dataloading import score_based_tile_merging

from ._base_model import BaseModel
from ._instance_segmentation_mixin import InstanceSegmentationMixin
from ._semantic_segmentation_mixin import SemanticSegmentationMixin
from .heads import CoarseClassificationHead, InstanceEmbeddingHead, OneFormer3DHead


class Oneformer3D(BaseModel, InstanceSegmentationMixin, SemanticSegmentationMixin):
    r"""
    OneFormer3D model for panoptic segmentation.

    Args:
        backbone_model: Configuration of the backbone model.
        class_distribution: Array containing the number of points for each class.
        epochs: Number of training epochs.
        id_to_class: Mapping from numeric semantic class IDs to class names.
        oneformer_3d_head: Configuration of the OneFormer3D model head.
        task: Task for which to train the model. This model only supports :code:`"panoptic_segmentation"`.
        coarse_semantic_segmentation_head: Configuration of the coarse semantic segmentation head. Must be specified if
            a treeisoNet-style query initializer is used. Defaults to :code:`None`.
        instance_embedding_head: Configuration of the instance embedding head. Must be specified if a ForestFormer3D
            query initializer is used. Defaults to :code:`None`.
        instance_segmentation_config: Configuration object containing settings specific to the instance segmentation
            task.
        resolve_instance_overlaps: If :code:`True`, any points that remain assigned to multiple instances after
            non-maximum suppression are assigned to the instance with the highest quality score. If :code:`False`,
            overlapping points are assigned arbitrarily among the instances that contain them.
        sampling_class_weight: Weighting scheme used for sampling of model inputs: :code:`"unweighted"` |
            :code:`"linear"` | :code:`"square_root"`. Defaults to :code:`square_root`.

    Raises:
        ValueError: If :code:`coarse_semantic_seg_head` is :code:`None` and crown top query initialization with
            :code:`target_classes` != :code:`None` is used.
        ValueError: If :code:`coarse_semantic_seg_head` is :code:`None` and ForestFormer3D query initialization with
            :code:`target_classes` != :code:`None` is used.
        ValueError: If :code:`instance_embedding_head` is :code:`None` and ForestFormer3D query initialization is used.
        ValueError: If :code:`coarse_semantic_seg_head` is :code:`None` and TreeisoNet query initialization is used.

    For additional keyword arguments, see the documentation of :code:`pointtorch_dev.models.BaseModel`.
    """

    supported_tasks = ["panoptic_segmentation"]

    def __init__(  # pylint: disable=too-many-instance-attributes, too-many-positional-arguments, too-many-locals, too-many-branches
        self,
        backbone_model: BackboneModelConfig,
        class_distribution: npt.NDArray,
        epochs: int,
        id_to_class: Dict[int, str],
        oneformer_3d_head: OneFormer3DHeadConfig,
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        *,
        coarse_semantic_segmentation_head: Optional[CoarseSemanticSegmentationHeadConfig] = None,
        instance_embedding_head: Optional[InstanceEmbeddingHeadConfig] = None,
        instance_segmentation_config: Optional[InstanceSegmentationConfig] = None,
        resolve_instance_overlaps: bool = False,
        sampling_class_weight: Literal["unweighted", "linear", "square_root"] = "square_root",
        **kwargs,
    ):
        super().__init__(backbone_model, epochs, task, **kwargs)

        self.save_hyperparameters()

        self._instance_seg_config = instance_segmentation_config or InstanceSegmentationConfig()
        self._resolve_instance_overlaps = resolve_instance_overlaps

        self._id_to_class = id_to_class
        self._class_to_id = self.class_to_id(id_to_class)
        self._num_classes = len(id_to_class)
        self._class_distribution = class_distribution

        oneformer_3d_head_config = asdict(oneformer_3d_head)
        oneformer_3d_head_config.pop("query_initializers")

        self.warmup_epochs = oneformer_3d_head_config.pop("warmup_epochs", 0)

        self.coarse_semantic_seg_head: Optional[CoarseClassificationHead] = None
        self.instance_embedding_head: Optional[InstanceEmbeddingHead] = None

        with_coarse_semantic_segmentation = False
        coarse_id_to_class = None
        coarse_class_to_id = None

        for query_initializer_config in oneformer_3d_head.query_initializers:
            if query_initializer_config.type not in ["crown_top", "forest_former_3d", "treeiso_net"]:
                continue

            if (
                coarse_semantic_segmentation_head is None
                and query_initializer_config.type == "forest_former_3d"
                and query_initializer_config.target_classes is not None
            ):
                raise ValueError(
                    "Target classes were specified for the crown top query initializer but no coarse segmentation "
                    + "head was specified."
                )
            if (
                coarse_semantic_segmentation_head is None
                and query_initializer_config.type == "crown_top"
                and query_initializer_config.target_classes is not None
            ):
                raise ValueError(
                    "Target classes were specified for the crown top query initializer but no coarse segmentation "
                    + "head was specified."
                )
            if coarse_semantic_segmentation_head is None and query_initializer_config.type == "treeiso_net":
                raise ValueError("A coarse segmentation head must be specified for treeisoNet query initialization.")

            if coarse_semantic_segmentation_head is not None:
                self.coarse_semantic_seg_head = CoarseClassificationHead(
                    self.backbone_model.output_channels(),
                    class_to_id=self._class_to_id,
                    class_distribution=class_distribution,
                    sampling_class_weight=sampling_class_weight,
                    **asdict(coarse_semantic_segmentation_head),
                )
                with_coarse_semantic_segmentation = True
                coarse_id_to_class = self.coarse_semantic_seg_head.id_to_class()
                coarse_class_to_id = self.coarse_semantic_seg_head.class_to_id()

            break

        for query_initializer_config in oneformer_3d_head.query_initializers:
            if query_initializer_config.type not in ["forest_former_3d"]:
                continue

            if instance_embedding_head is None:
                raise ValueError(
                    "An instance embedding head must be specified for ForestFormer3D query initialization."
                )

            self.instance_embedding_head = InstanceEmbeddingHead(
                input_channels=self.backbone_model.output_channels(),
                class_to_id=self._class_to_id,
                invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                **asdict(instance_embedding_head),
            )
            break

        self.oneformer_3d_head = OneFormer3DHead(
            input_channels=self.backbone_model.output_channels(),
            num_classes=self._num_classes,
            query_initializers=oneformer_3d_head.query_initializers,
            class_distribution=class_distribution,
            invalid_instance_id=self._instance_seg_config.invalid_instance_id,
            coarse_class_to_id=coarse_class_to_id,
            **oneformer_3d_head_config,
        )

        for state_config in self.semantic_segmentation_state(with_coarse_semantic_segmentation):
            self.add_state_array(**state_config)

        for metric_config in self.semantic_segmentation_metrics(cast(Dict[int, str], id_to_class), coarse_id_to_class):
            self.add_metric(**metric_config)

        for output_column_config in self.semantic_segmentation_output_columns(with_coarse_semantic_segmentation):
            self.add_output_column(**output_column_config)

        detection_matching_method = self._instance_seg_config.detection_metric_matching_method
        segmentation_matching_method = self._instance_seg_config.segmentation_metric_matching_method

        for state_config in self.instance_segmentation_state(self._instance_seg_config.invalid_instance_id):
            self.add_state_array(**state_config)

        for metric_config in self.instance_segmentation_metrics(
            detection_matching_method,  # type: ignore[arg-type]
            segmentation_matching_method,  # type: ignore[arg-type]
            self._instance_seg_config.invalid_instance_id,
        ):
            self.add_metric(**metric_config)

        for output_column_config in self.instance_segmentation_output_columns():
            self.add_output_column(**output_column_config)

        self.add_state_dict("instance_scores")

    @property
    def _is_in_warmup(self) -> bool:
        """Whether the model is currently in the OneFormer3D head warmup phase."""
        if self.warmup_epochs <= 0 or self.trainer is None:
            return False
        return self.current_epoch < self.warmup_epochs

    def _freeze_oneformer_3d_head(self) -> None:
        """Freezes the OneFormer3D head during warmup."""
        for param in self.oneformer_3d_head.parameters():
            param.requires_grad = False

    def _unfreeze_oneformer_3d_head(self) -> None:
        """Unfreezes the OneFormer3D head after warmup completes."""
        for param in self.oneformer_3d_head.parameters():
            param.requires_grad = True

    def forward(  # pylint: disable=too-many-positional-arguments
        self,
        points: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        batch: Dict[str, Any],
        buffer_mask: torch.Tensor,
    ) -> Dict[str, Union[torch.Tensor, Dict[str, Any]]]:
        r"""
        Forward pass of the model.

        Args:
            points: Model input points (xyz-coordinates and, optionally, additional per-point features)
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            batch: Dictionary containing the model inputs and during training and evaluation also targets.
                May be used to retrieve additional model inputs or add additional model targets to the output.
            buffer_mask: Boolean mask indicating which points are located in the buffer area of the input point clouds.

        Returns: A dictionary containing the model predictions with the following keys:
            - :code:`"oneformer_3d"`: Dictionary containing the outputs of the OneFormer3D head
            - :code:`"semantic_segmentation"`: Semantic segmentation logits
            - :code:`"coarse_semantic_segmentation"`: Coarse semantic segmentation logits, if ForestFormer3D or
              TreeisoNet query initializer is used.
            - :code:`"instance_embeddings"`: Instance embedding vectors, if ForestFormer3D query initializer is used.
            - :code:`"coarse_semantic_segmentation_target"`: Coarse semantic segmentation ground-truth labels
              computed from the semantic segmentation labels, if ForestFormer3D query initializer is used and
              labels are provided in :code:`batch`.

        Shape:
            - :attr:`points`: :math:`(N, D)`
            - :attr:`batch_indices`: :math:`(N)`
            - :attr:`point_cloud_sizes`: :math:`(B)`
            - :attr:`center_mask`: :math:`(N)`
            - Output:
                - :code:`semantic_segmentation`: :math:`(N, C)`
                - :code:`coarse_semantic_segmentation`: :math:`(N, C')`
                - :code:`instance_embeddings`: :math:`(N, E)`
                - :code:`coarse_semantic_segmentation_target`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
            | :math:`D` = number of input feature channels
            | :math:`B` = batch size
            | :math:`C` = number of semantic classes
            | :math:`C'` = number of coarse semantic classes
            | :math:`E` = number of embedding dimensions
        """

        backbone_features = self.backbone_model(points, batch_indices, point_cloud_sizes)

        output = {}

        semantic_labels = None
        if self.coarse_semantic_seg_head is not None:
            output["coarse_semantic_segmentation"] = self.coarse_semantic_seg_head(backbone_features)
            semantic_labels = torch.argmax(output["coarse_semantic_segmentation"], dim=-1)

            if "semantic_segmentation_target" in batch:
                output["coarse_semantic_segmentation_target"] = self.coarse_semantic_seg_head.class_remapping[
                    cast(torch.Tensor, batch["semantic_segmentation_target"])
                ]

        if self.instance_embedding_head is not None:
            output["instance_embeddings"] = self.instance_embedding_head(backbone_features)

        if not (self.training and self._is_in_warmup):
            output["oneformer_3d"] = self.oneformer_3d_head(
                points,
                backbone_features,
                batch_indices,
                point_cloud_sizes,
                instance_embeddings=output.get("instance_embeddings"),
                semantic_labels=semantic_labels,
            )
            output["semantic_segmentation"] = output["oneformer_3d"]["semantic_segmentation"]

        return output

    def compute_loss(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Computes the loss.

        Args:
            batch: A dictionary containing the ground-truth information and the outputs of the forward method for the
                current batch.

        Returns: Tuple with the following elements:
            - :code:`loss`: Scalar loss value.
            - :code:`loss_dict`: A dictionary containing the losses of the individual model heads with the keys
              :code:`"oneformer_3d"` and, optionally, :code:`"coarse_semantic_segmentation"` and
              :code:`"instance_embeddings"`.
        """

        device = cast(torch.Tensor, batch["points"]).device
        loss = torch.tensor(0.0, device=device, dtype=torch.float)
        loss_dict: Dict[str, torch.Tensor] = {}

        if not (self.training and self._is_in_warmup):
            local_loss = self.oneformer_3d_head.compute_loss(
                batch["oneformer_3d"],
                cast(torch.Tensor, batch["semantic_segmentation_target"]),
                cast(torch.Tensor, batch["instance_segmentation_target"]),
                cast(List[Dict[int, float]], batch["instance_size_ratios"]),
                cast(torch.Tensor, batch["batch_indices"]),
            )
            loss += local_loss
            loss_dict["oneformer_3d"] = local_loss

        if self.coarse_semantic_seg_head is not None:
            local_loss = self.coarse_semantic_seg_head.compute_loss(
                cast(torch.Tensor, batch["coarse_semantic_segmentation"]),
                cast(torch.Tensor, batch["coarse_semantic_segmentation_target"]),
            )
            loss = loss + local_loss
            loss_dict["coarse_semantic_segmentation"] = local_loss

        if self.instance_embedding_head is not None:
            local_loss = self.instance_embedding_head.compute_loss(
                cast(torch.Tensor, batch["instance_embeddings"]),
                cast(torch.Tensor, batch["instance_segmentation_target"]),
                cast(torch.Tensor, batch["batch_indices"]),
            )
            loss += local_loss
            loss_dict["instance_embeddings"] = local_loss

        return loss, loss_dict

    def on_train_epoch_start(self) -> None:
        """Called in the training loop at the very start of the epoch."""
        super().on_train_epoch_start()

        if self.warmup_epochs <= 0:
            return

        if self.current_epoch < self.warmup_epochs:
            self._freeze_oneformer_3d_head()
        elif self.current_epoch == self.warmup_epochs:
            self._unfreeze_oneformer_3d_head()

    def postprocess_predictions(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        A hook that is called during validation, testing, and prediction steps after calling the :code:`forward` and
        :code:`compute_loss`.

        Implements the following post-processing steps:
            - Applies argmax to the segmentation logits
            - Computes the coarse semantic segmentation ground-truth labels for points not selected as model input from
              the semantic segmentation labels if :code:`coarse_semantic_seg_head` is not :code:`None` and labels are
              present.
            - Applies argmax to the coarse semantic segmentation logits if :code:`coarse_semantic_seg_head` is not
              :code:`None`.
            - Computes the predicted instance IDs and scores from the outputs of the OneFormer3D head.

        Args:
            batch: A dictionary containing the ground-truth information and the outputs of the forward method for the
                current batch (modified in place).

        Returns: Updated batch dictionary with the following keys added:
            - :code:`"instance_segmentation"`: Predicted instance IDs
            - :code:`"instance_scores"`: Quality scores of the predicted instances
            - :code:`"coarse_semantic_segmentation_target_not_selected"`: Coarse semantic segmentation labels for points
              not selected as model input, if semantic segmentation labels are provided in :code:`batch`

        Shape:
            - Output:
                - :code:`instance_segmentation`: :math:`(N)`
                - :code:`instance_scores`: :math:`(I)`
                - :code:`coarse_semantic_segmentation_target_not_selected`: :math:`(N')`

            | where
            |
            | :math:`N` = number of points
            | :math:`N'` = number of points not selected as model input
            | :math:`I` = number of instances
        """

        batch["semantic_segmentation"] = torch.argmax(batch["semantic_segmentation"], dim=-1).to(torch.long)

        if self.coarse_semantic_seg_head is not None:
            batch["coarse_semantic_segmentation"] = torch.argmax(batch["coarse_semantic_segmentation"], dim=-1).to(
                torch.long
            )

            if "semantic_segmentation_target_not_selected" in batch:
                batch["coarse_semantic_segmentation_target_not_selected"] = (
                    self.coarse_semantic_seg_head.class_remapping[batch["semantic_segmentation_target_not_selected"]]
                )

        instance_proposals, instance_scores = self.oneformer_3d_head.get_instance_proposals(
            batch["oneformer_3d"], batch["batch_indices"]
        )

        instance_ids = torch.full(
            (len(batch["points"]),),
            fill_value=self._instance_seg_config.invalid_instance_id,
            dtype=torch.long,
            device=batch["points"].device,
        )

        batch_size = len(batch["point_cloud_sizes"])
        instance_scores_dict: Dict[int, Dict[int, float]] = {batch_idx: {} for batch_idx in range(batch_size)}

        for instance_idx, (instance_proposal, instance_score) in enumerate(zip(instance_proposals, instance_scores)):
            instance_id = self._instance_seg_config.invalid_instance_id + 1 + instance_idx
            instance_ids[instance_proposal] = instance_id

            batch_idx = batch["batch_indices"][instance_proposal[0]].item()
            instance_scores_dict[batch_idx][instance_id] = instance_score.item()

        batch["instance_segmentation"] = instance_ids
        batch["instance_scores"] = [instance_scores_dict[batch_idx] for batch_idx in range(batch_size)]

        return batch

    def _merge_tiles(  # pylint: disable=too-many-positional-arguments
        self,
        state_array_key: str,
        tile_labels: npt.NDArray,
        is_in_center: npt.NDArray,
        is_in_buffer: npt.NDArray,
        point_indices: npt.NDArray,
        state_array: npt.NDArray,
        tile_dict: Dict[str, Any],
        dataset_partition: Literal["train", "val", "test", "predict"],
    ) -> npt.NDArray:
        """
        Merges the labels for a new tile with those of the already predicted tiles. This method implements the merging
        of predicted instances and delegates the merging of other outputs to the super class. Instances are merged
        using score-based merging.

        Args:
            state_array_key: Unique identifier of the state array in which to insert the predictions.
            tile_labels: Labels for the new tile.
            is_in_center: Boolean mask indicating which points of the new tile are in the center area (i.e., the area to
                keep when stitching tiles).
            is_in_buffer: Boolean mask indicating which points of the new tile are in the buffer area.
            point_indices: Indices of the points in the new tile within the state array.
            state_array: State array in which to insert the predictions (can be modified in place).
            tile_dict: Dictionary containing all model inputs and outputs for the new tile, which can be used to
                implement more advanced merging approaches. The keys of the dictionary depend on the model architecture.
            dataset_partition: Subset the point cloud to be processed belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.

        Returns:
            Updated state array with merged state (the state array may also be modified in place).
        """

        if state_array_key != "instance_segmentation":
            return super()._merge_tiles(
                state_array_key,
                tile_labels,
                is_in_center,
                is_in_buffer,
                point_indices,
                state_array,
                tile_dict,
                dataset_partition,
            )

        dataset_id = tile_dict["dataset_id"]
        instance_scores_state_dict: Dict[int, float] = getattr(self, "state_dict_instance_scores")[dataset_partition][
            dataset_id
        ]

        invalid_instance_id = self._instance_seg_config.invalid_instance_id

        merged_instance_ids, merged_instance_scores = score_based_tile_merging(
            state_array,
            tile_labels,
            point_indices,
            is_in_buffer,
            instance_scores_state_dict,
            cast(Dict[int, float], tile_dict["instance_scores"]),
            min_instance_score=self.oneformer_3d_head.min_instance_score,
            invalid_instance_id=invalid_instance_id,
            matrix_nms_kernel=self.oneformer_3d_head.matrix_nms_kernel,
            device=cast(torch.Tensor, tile_dict["instance_segmentation"]).device,
            resolve_overlaps=self._resolve_instance_overlaps,
        )

        instance_scores_state_dict.clear()
        instance_scores_state_dict.update(merged_instance_scores)

        return merged_instance_ids
