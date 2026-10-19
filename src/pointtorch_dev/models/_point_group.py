"""PointGroup model for panoptic segmentation."""

__all__ = ["PointGroup"]

from dataclasses import asdict
from typing import Any, cast, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from pointtorch.operations.numpy import (
    compute_pairwise_ious,
    make_labels_consecutive,
    non_max_suppression,
    resolve_instance_overlaps,
)
import torch

from pointtorch_dev.config import (
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceOffsetHeadConfig,
    InstanceSegmentationConfig,
    ScoreNetConfig,
    SemanticSegmentationHeadConfig,
)
from pointtorch_dev.config.backbone_models import BackboneModelConfig
from pointtorch_dev.config.tile_mergers import (
    TileMergerConfig,
    ForAiNetOverlapBasedTileMergerConfig,
    OverlapBasedTileMergerConfig,
    ScoreBasedTileMergerConfig,
)
from pointtorch_dev.losses.instance_segmentation import ScoreNetLoss

from .heads import (
    ClassificationHead,
    CoarseClassificationHead,
    InstanceEmbeddingHead,
    InstanceOffsetHead,
    ScoreNet,
)
from ._base_model import BaseModel
from ._instance_segmentation_mixin import InstanceSegmentationMixin
from ._semantic_segmentation_mixin import SemanticSegmentationMixin
from .tile_mergers import (
    ForAiNetOverlapBasedTileMerger,
    ScoreBasedTileMerger,
    OverlapBasedTileMerger,
    DefaultTileMerger,
)


class PointGroup(  # pylint: disable=too-many-instance-attributes
    BaseModel, InstanceSegmentationMixin, SemanticSegmentationMixin
):
    """
    PointGroup model for instance segmentation.

    Args:
        backbone_model: Configuration of the backbone model.
        epochs: Number of training epochs.
        task: Task for which to train the model. This model supports :code:`"instance_segmentation"` and
            :code:`"panoptic_segmentation"`.
        semantic_segmentation_head: Configuration of the semantic segmentation model head.
        coarse_semantic_segmentation_heads: Configurations of the coarse semantic segmentation model heads. If set to
            :code:`None`, no such model heads are used.
        instance_embedding_head: Configuration of an instance segmentation model head that predicts instance embeddings.
            If set to :code:`None`, no such model head is used.
        instance_offset_head: Configuration of an instance segmentation model head that predicts offset vectors towards
            the instance centers. If set to :code:`None`, no such model head is used.
        score_net: Configuration of the ScoreNet module for predicting quality scores of the predicted instances.
            If set to :code:`None`, no such module is created.
        class_distribution: Array containing the number of points for each class. The class distribution should
            correspond to the distribution of the model inputs and if the sampling of the model inputs involves any
            over- or undersampling the class distribution should reflect this.
        coarse_instance_masking_head: Name of the coarse semantic segmentation head to use for instance masking.
            Defaults to :code:`None`.
        id_to_class: Mapping from numeric semantic class IDs to class names. Must be specified if :code:`task` is
            :code:`"panoptic_segmentation"`.
        allow_partial_labels: Whether datasets for which only some classes are compatible with a segmentation head
            should be partially included in its loss computation. Defaults to :code:`True`. Only relevant when training
            with heterogenously labeled data.
        include_buffer_in_loss: Whether points in the buffer area of a tile should be included in the loss computation.
            Defaults to :code:`True`.
        instance_segmentation_config: Configuration object containing settings specific to the instance segmentation
            task.
        labeling_types: Mapping of dataset IDs to semantic labeling types for heterogeneous-label training. Defaults to
            :code:`None`.
        class_distribution_per_labeling_type: Per-labeling-type semantic class distributions for heterogeneous-label
            training. Defaults to :code:`None`.
        class_aggregation_per_labeling_type: Per-labeling-type class aggregations for heterogeneous-label training.
            Defaults to :code:`None`.
        class_to_id_per_labeling_type: Per-labeling-type class-to-ID mappings for heterogeneous-label training. Defaults
            to :code:`None`.
        invalid_instance_id: A target value that marks points not belonging to any instance.
        unlabeled_instance_id: A target value that is ignored in the instance segmentation loss and metric computation.
        unlabeled_class_id: A target value that is ignored in the semantic segmentation loss and metric computation.
        tile_merger: Merging strategy to be used to merge predicted instances from neighboring tiles. Defaults to
            :code:`None`, which means that an overlap-based merger is used. Only relevant if :code:`task` !=
            :code:`"panoptic_segmentation"`.

    For additional keyword arguments, see the documentation of :code:`pointtorch_dev.models.BaseModel`.

    Raises:
        ValueError: If :code:`task` is :code:`"semantic_segmentation"` and :code:`class_distribution` or
            :code:`id_to_class` is :code:`None`.
        ValueError: If both :code:`instance_embedding_head` and :code:`instance_offset_head` are :code:`None`.
        ValueError: If :code:`task` is :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"` and an invalid
            tile merger is specified.
        ValueError: If :code:`task` is :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"` and a
            score-based tile merger is configured but :code:`score_net` is :code:`None`.
        ValueError: If :code:`invalid_instance_id` is :code:`None`.
    """

    supported_tasks = ["instance_segmentation", "panoptic_segmentation"]

    def __init__(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements, too-many-arguments
        self,
        backbone_model: BackboneModelConfig,
        epochs: int,
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        *,
        semantic_segmentation_head: Optional[SemanticSegmentationHeadConfig] = None,
        coarse_semantic_segmentation_heads: Optional[List[CoarseSemanticSegmentationHeadConfig]] = None,
        instance_embedding_head: Optional[InstanceEmbeddingHeadConfig] = None,
        instance_offset_head: Optional[InstanceOffsetHeadConfig] = None,
        score_net: Optional[ScoreNetConfig] = None,
        class_distribution: Optional[npt.NDArray] = None,
        coarse_instance_masking_head: Optional[str] = None,
        id_to_class: Optional[Dict[int, str]] = None,
        allow_partial_labels: bool = True,  # pylint: disable=unused-argument
        include_buffer_in_loss: bool = True,
        instance_segmentation_config: Optional[InstanceSegmentationConfig] = None,
        labeling_types: Optional[Dict[str, str]] = None,
        class_distribution_per_labeling_type: Optional[Dict[str, npt.NDArray]] = None,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        invalid_instance_id: Optional[int] = -1,
        unlabeled_instance_id: Optional[int] = None,
        unlabeled_class_id: Optional[int] = -1,
        tile_merger: Optional[TileMergerConfig] = None,
        **kwargs,
    ):
        super().__init__(backbone_model, epochs, task, **kwargs)

        self.save_hyperparameters(
            ignore=["input_files", "save_input_dir", "save_intermediate_results_dir", "labeling_types"]
        )

        self._instance_seg_config = instance_segmentation_config or InstanceSegmentationConfig()

        if invalid_instance_id is None:
            raise ValueError("Invalid instance ID must be specified for PointGroup.")

        self._invalid_instance_id = invalid_instance_id

        if task != "semantic_segmentation":
            tile_mergers = {
                ForAiNetOverlapBasedTileMergerConfig: ForAiNetOverlapBasedTileMerger,
                OverlapBasedTileMergerConfig: OverlapBasedTileMerger,
                ScoreBasedTileMergerConfig: ScoreBasedTileMerger,
            }

            if tile_merger is None:
                tile_merger = OverlapBasedTileMergerConfig()

            tile_merger_config = asdict(tile_merger)

            if type(tile_merger) in tile_mergers:
                if isinstance(tile_merger, ScoreBasedTileMergerConfig) and score_net is None:
                    raise ValueError("A score-based tile merger was configured but no ScoreNet.")
                if isinstance(tile_merger, OverlapBasedTileMergerConfig) and (
                    tile_merger.instance_write_resolution == "probability" or tile_merger.use_soft_overlap
                ):
                    raise ValueError("Probabilistic mask resolution and soft overlaps are not supported by PointGroup.")
                tile_merger_config["invalid_instance_id"] = self._invalid_instance_id
                self._tile_merger = tile_mergers[type(tile_merger)](**tile_merger_config)
            else:
                raise ValueError(
                    f"Invalid merging strategy '{type(tile_merger)}' for PointGroup.\n"
                    f"Available strategies: {', '.join([key.__name__ for key in tile_mergers])}."
                )
        else:
            self._tile_merger = DefaultTileMerger()

        self._include_buffer_in_loss = include_buffer_in_loss
        self._labeling_types = labeling_types

        self._id_to_class = id_to_class
        self._class_to_id: Optional[Dict[str, int]] = self.class_to_id(id_to_class) if id_to_class is not None else None
        self._num_classes: Optional[int] = len(id_to_class) if id_to_class is not None else None
        self._class_distribution = class_distribution

        self.semantic_seg_head: Optional[ClassificationHead] = None
        self.coarse_semantic_seg_heads = torch.nn.ModuleDict()
        self.instance_offset_head: Optional[InstanceOffsetHead] = None
        self.instance_embedding_head: Optional[InstanceEmbeddingHead] = None

        # ScoreNet for instance segmentation tasks
        self.score_net: Optional[torch.nn.Module] = None
        self.score_net_loss: Optional[torch.nn.Module] = None
        self._score_net_loss_weight = asdict(score_net).pop("loss_weight", 1.0) if score_net is not None else 1.0

        coarse_id_to_class = {}

        if task == "panoptic_segmentation":
            if class_distribution is None:
                raise ValueError("Class distribution must be specified for semantic segmentation tasks.")
            if id_to_class is None:
                raise ValueError("Class ID to name mapping must be specified for semantic segmentation tasks.")

            if semantic_segmentation_head is None:
                semantic_segmentation_head = SemanticSegmentationHeadConfig()

            self.semantic_seg_head = ClassificationHead(
                input_channels=self.backbone_model.output_channels(),
                class_to_id=cast(Dict[str, int], self._class_to_id),
                class_distribution=class_distribution,
                allow_partial_labels=allow_partial_labels,
                class_distribution_per_labeling_type=class_distribution_per_labeling_type,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=unlabeled_class_id,
                **asdict(semantic_segmentation_head),
            )

            if coarse_semantic_segmentation_heads is not None:
                for head_config in coarse_semantic_segmentation_heads:
                    head_config_dict = asdict(head_config)
                    head_name = head_config_dict.pop("name")
                    coarse_head = CoarseClassificationHead(
                        len(cast(Dict[str, int], self._class_to_id)),
                        class_to_id=cast(Dict[str, int], self._class_to_id),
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

        if instance_offset_head is None and instance_embedding_head is None:
            raise ValueError("At least one instance segmentation head must be specified.")

        if task == "panoptic_segmentation":
            if coarse_instance_masking_head is not None:
                if coarse_instance_masking_head not in self.coarse_semantic_seg_heads:
                    raise ValueError(
                        "The instance segmentation heads were configured to use the coarse semantic segmentation "
                        + f"results from the head {coarse_instance_masking_head} but no such head exists"
                    )
                masking_class_to_id: Optional[Dict[str, int]] = {
                    class_name: class_id
                    for class_id, class_name in cast(
                        CoarseClassificationHead, self.coarse_semantic_seg_heads[coarse_instance_masking_head]
                    )
                    .id_to_class()
                    .items()
                }
            else:
                masking_class_to_id = self._class_to_id
        else:
            masking_class_to_id = None

        if instance_embedding_head is not None:
            self.instance_embedding_head = InstanceEmbeddingHead(
                input_channels=self.backbone_model.output_channels(),
                class_to_id=masking_class_to_id,
                invalid_instance_id=self._invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                **asdict(instance_embedding_head),
            )

        if instance_offset_head is not None:
            self.instance_offset_head = InstanceOffsetHead(
                input_channels=self.backbone_model.output_channels(),
                class_to_id=masking_class_to_id,
                invalid_instance_id=self._invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                **asdict(instance_offset_head),
            )

        if score_net is not None:
            self.score_net = ScoreNet(
                self.backbone_model.output_channels() + 3,
                blocks=score_net.blocks,
                encoder_channels=score_net.encoder_channels,
            )
            self.score_net_loss = ScoreNetLoss(
                invalid_instance_id=self._invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                lower_threshold=score_net.lower_threshold,
                upper_threshold=score_net.upper_threshold,
            )

            self.add_state_dict("instance_scores")

        if task == "panoptic_segmentation":
            for state_config in self.semantic_segmentation_state(list(self.coarse_semantic_seg_heads.keys())):
                self.add_state_array(**state_config)

            for metric_config in self.semantic_segmentation_metrics(
                cast(Dict[int, str], id_to_class),
                coarse_id_to_class=coarse_id_to_class,
                unlabeled_class_id=unlabeled_class_id,
            ):
                self.add_metric(**metric_config)

            for output_column_config in self.semantic_segmentation_output_columns(
                list(self.coarse_semantic_seg_heads.keys())
            ):
                self.add_output_column(**output_column_config)

        for state_config in self.instance_segmentation_state(self._invalid_instance_id):
            self.add_state_array(**state_config)

        detection_matching_method = self._instance_seg_config.detection_metric_matching_method
        segmentation_matching_method = self._instance_seg_config.segmentation_metric_matching_method

        for metric_config in self.instance_segmentation_metrics(
            detection_matching_method,  # type: ignore[arg-type]
            self._instance_seg_config.detection_metric_count_fp_if_matched_with_fn,
            segmentation_matching_method,  # type: ignore[arg-type]
            self._instance_seg_config.detection_metric_average,  # type: ignore[arg-type]
            self._instance_seg_config.segmentation_metric_average,  # type: ignore[arg-type]
            self._invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
        ):
            self.add_metric(**metric_config)

        for output_column_config in self.instance_segmentation_output_columns():
            self.add_output_column(**output_column_config)

        for state_dict_key in self._tile_merger.additional_state_dicts():
            if state_dict_key not in self._state_dict_config:
                self.add_state_dict(state_dict_key)

    def forward(  # pylint: disable=too-many-positional-arguments, too-many-locals, too-many-branches
        self,
        points: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        batch: Dict[str, Union[List[str], torch.Tensor]],
        buffer_mask: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        r"""
        Forward pass of the model. Must be overwritten in subclasses to implement model-specific behaviour.

        Args:
            points: Model input points (xyz-coordinates and, optionally, additional per-point features)
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            batch: Dictionary containing the model inputs and during training and evaluation also targets.
                May be used to retrieve additional model inputs or add additional model targets to the output.
            buffer_mask: Boolean mask indicating which points are located in the buffer area of the input point clouds.
                Only provided if a buffer region exists.


        Returns: A dictionary containing the model predictions with the following keys:
            - :code:`"instance_embeddings"`: Instance embedding vectors, if the instance embedding head is used.
            - :code:`"instance_offsets"`: Instance offset vectors, if the instance offset head is used.
            - :code:`"semantic_segmentation"`: Semantic segmentation logits if the model includes a semantic
              segmentation head.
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
            - :attr:`center_mask`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
            | :math:`D` = number of input feature channels
            | :math:`B` = batch size

        Shape:
            - :attr:`x`: :math:`(N, D)`
            - :attr:`batch_indices`: :math:`(N)`
            - :attr:`point_cloud_sizes`: :math:`(B)`
            - :attr:`center_mask`: :math:`(N)`
            - Output: :math:`(N, C)` for semantic segmentation logits, :math:`(N, C')` for coarse semantic segmentation
              logits, :math:`(N, E)` for instance segmentation embeddings, :math:`(N, O)` for instance segmentation
              offsets, and :math:`(N)` for instance IDs.

            | where
            |
            | :math:`N` = number of points
            | :math:`D` = number of input feature channels
            | :math:`B` = batch size
            | :math:`C` = number of semantic classes
            | :math:`C'` = number of coarse semantic classes
            | :math:`O` = number of offset dimensions
            | :math:`E` = number of embedding dimensions
        """

        device = points.device

        backbone_features = self.backbone_model(points, batch_indices, point_cloud_sizes)

        output = {}
        for head_name, head in [
            ("semantic_segmentation", self.semantic_seg_head),
            ("instance_embeddings", self.instance_embedding_head),
            ("instance_offsets", self.instance_offset_head),
        ]:
            if head is not None:
                output[head_name] = head(backbone_features)

        labeling_types = self._labeling_types_for_batch(batch, labeling_types=self._labeling_types)
        if "semantic_segmentation_target" in batch and self.semantic_seg_head is not None:
            output["semantic_segmentation_target"] = self.semantic_seg_head.remap_target(
                cast(torch.Tensor, batch["semantic_segmentation_target"]),
                batch_indices,
                labeling_types=labeling_types,
            )

        for head_name, coarse_head in self.coarse_semantic_seg_heads.items():
            output[f"semantic_segmentation_{head_name}"] = coarse_head(
                cast(torch.Tensor, output["semantic_segmentation"])
            )

            if "semantic_segmentation_target" in batch:
                output[f"semantic_segmentation_{head_name}_target"] = cast(
                    CoarseClassificationHead, coarse_head
                ).remap_target(
                    cast(torch.Tensor, batch["semantic_segmentation_target"]),
                    batch_indices=batch_indices,
                    labeling_types=labeling_types,
                )

        if not self.training or self.score_net is not None:
            instance_proposals = []
            instance_proposal_sizes = []

            semantic_segmentation_labels = None
            if self.hparams["task"] == "panoptic_segmentation":
                coarse_instance_masking_head = self.hparams["coarse_instance_masking_head"]
                if coarse_instance_masking_head is not None:
                    semantic_segmentation_labels = output[f"semantic_segmentation_{coarse_instance_masking_head}"]
                else:
                    semantic_segmentation_labels = output["semantic_segmentation"]
                semantic_segmentation_labels = torch.argmax(semantic_segmentation_labels, dim=-1)

            for head_name, head in [
                ("instance_embeddings", self.instance_embedding_head),
                ("instance_offsets", self.instance_offset_head),
            ]:
                if head is None:
                    continue

                if head_name == "instance_embeddings":
                    args = [output[head_name], batch_indices]
                else:
                    args = [points[:, :3], output[head_name], batch_indices]

                current_instance_proposals = head.get_instance_proposals(  # type: ignore[misc]
                    *args, semantic_segmentation_labels=semantic_segmentation_labels
                )
                for instance_proposal in current_instance_proposals:
                    if buffer_mask is not None and buffer_mask[instance_proposal].all():
                        continue
                    if len(instance_proposal) == 0:
                        continue
                    instance_proposals.append(instance_proposal)
                    instance_proposal_sizes.append(len(instance_proposal))

            if len(instance_proposals) > 0:
                output["instances"] = torch.concatenate(instance_proposals)
            else:
                output["instances"] = torch.empty((0,), device=device, dtype=torch.long)
            output["instance_sizes"] = torch.tensor(instance_proposal_sizes, device=device, dtype=torch.long)
            output["instance_batch_indices"] = torch.repeat_interleave(
                torch.arange(len(output["instance_sizes"]), device=device, dtype=torch.long), output["instance_sizes"]
            )

        if self.score_net is not None:
            if len(output["instance_sizes"]) > 0:
                instance_coords = points[output["instances"], :3]
                instance_features_backbone = backbone_features[output["instances"]]

                output["instance_score_logits"] = self.score_net(
                    torch.column_stack([instance_coords, instance_features_backbone]),
                    output["instance_batch_indices"],
                    output["instance_sizes"],
                )
            else:
                output["instance_score_logits"] = torch.empty((0,), device=device, dtype=torch.long)
            output["instance_scores"] = torch.nn.functional.sigmoid(output["instance_score_logits"])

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
            - :code:`loss_dict`: A dictionary containing the losses of the individual model heads. Depending on the
              model configuration, the dictionary may contain the following keys: :code:`"semantic_segmentation"`,
              :code:`"coarse_semantic_segmentation"`, :code:`"instance_embeddings"`, :code:`"instance_offsets"`, and
              :code:`"score_net"`.
        """

        batch = batch.copy()

        device = cast(torch.Tensor, batch["points"]).device
        loss = torch.tensor(0.0, device=device, dtype=torch.float)
        loss_dict: Dict[str, torch.Tensor] = {}

        if self.score_net is not None and len(batch["instances"]) > 0:
            local_loss = self._score_net_loss_weight * self.score_net_loss(  # type: ignore[misc]
                batch["instance_score_logits"],
                batch["instances"],
                batch["instance_sizes"],
                batch["instance_segmentation_target"],
            )
            loss = loss + local_loss
            loss_dict["score_net"] = local_loss

        if not self._include_buffer_in_loss and "is_in_buffer" in batch:
            center_indices = torch.nonzero(
                cast(torch.Tensor, torch.logical_not(cast(torch.Tensor, batch["is_in_buffer"])))
            ).view(-1)

            keys_to_filter = [
                "batch_indices",
                "semantic_segmentation",
                "semantic_segmentation_target",
                "instance_embeddings",
                "instance_offsets",
                "instance_segmentation_target",
                "instance_segmentation_offset_target",
            ]
            for head_name in self.coarse_semantic_seg_heads:
                keys_to_filter.extend(
                    [f"semantic_segmentation_{head_name}", f"semantic_segmentation_{head_name}_target"]
                )

            for key in keys_to_filter:
                if key in batch:
                    batch[key] = cast(torch.Tensor, batch[key])[center_indices]

        if self.semantic_seg_head is not None:
            local_loss = self.semantic_seg_head.compute_loss(
                cast(torch.Tensor, batch["semantic_segmentation"]),
                cast(torch.Tensor, batch["semantic_segmentation_target"]),
            )
            loss = loss + local_loss
            loss_dict["semantic_segmentation"] = local_loss

        for head_name, coarse_head in self.coarse_semantic_seg_heads.items():
            local_loss = cast(CoarseClassificationHead, coarse_head).compute_loss(
                cast(torch.Tensor, batch[f"semantic_segmentation_{head_name}"]),
                cast(torch.Tensor, batch[f"semantic_segmentation_{head_name}_target"]),
            )
            loss = loss + local_loss
            loss_dict[f"semantic_segmentation_{head_name}"] = local_loss

        if self.instance_embedding_head is not None:
            local_loss = self.instance_embedding_head.compute_loss(
                cast(torch.Tensor, batch["instance_embeddings"]),
                cast(torch.Tensor, batch["instance_segmentation_target"]),
                cast(torch.Tensor, batch["batch_indices"]),
            )
            loss += local_loss
            loss_dict["instance_embeddings"] = local_loss

        if self.instance_offset_head is not None:
            local_loss = self.instance_offset_head.compute_loss(
                cast(torch.Tensor, batch["instance_offsets"]),
                cast(torch.Tensor, batch["instance_segmentation_offset_target"]),
                cast(torch.Tensor, batch["instance_segmentation_target"]),
            )
            loss = loss + local_loss
            loss_dict["instance_offsets"] = local_loss

        return loss, loss_dict

    def postprocess_predictions(self, batch: Dict[str, Any], batch_idx: int, dataloader_idx: int = 0) -> Dict[str, Any]:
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
            batch_idx: Index of the input batch within the dataset.
            dataloader_idx: Index of the dataloader. During validation or sanity checking, index 0 is expected to
                correspond to the training set and index 1 to the validation set if :code:`compute_train_metrics` is
                :code:`True`. Otherwise, it is expected that there is only one dataloader.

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
        labeling_types = self._labeling_types_for_batch(batch, labeling_types=self._labeling_types)

        if self.hparams["task"] == "panoptic_segmentation":
            batch["semantic_segmentation"] = torch.argmax(
                cast(torch.Tensor, batch["semantic_segmentation"]), dim=-1
            ).to(torch.long)
        semantic_target_not_selected = cast(
            Optional[torch.Tensor], batch.get("semantic_segmentation_target_not_selected")
        )
        if semantic_target_not_selected is not None and self.semantic_seg_head is not None:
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

        batch["instance_segmentation"], instance_scores = self._postprocess_instance_proposals(
            cast(torch.Tensor, batch["points"]),
            len(cast(torch.Tensor, batch["point_cloud_sizes"])),
            cast(torch.Tensor, batch["instances"]),
            cast(torch.Tensor, batch["instance_batch_indices"]),
            cast(torch.Tensor, batch["instance_sizes"]),
            cast(torch.Tensor, batch["batch_indices"]),
            instance_score_logits=cast(Optional[torch.Tensor], batch.get("instance_score_logits", None)),
        )

        if instance_scores is not None:
            batch["instance_scores"] = instance_scores

        for key in ["instances", "instance_batch_indices", "instance_sizes", "instance_score_logits"]:
            batch.pop(key, None)

        return batch

    def _postprocess_instance_proposals(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        points: torch.Tensor,
        batch_size: int,
        instances: torch.Tensor,
        instance_batch_indices: torch.Tensor,
        instance_sizes: torch.Tensor,
        batch_indices: torch.Tensor,
        instance_score_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[int, float]]]]:
        r"""
        Merges the instance proposals using non-maximum suppression, resolves overlaps between the remaining instances
        and maps the instance IDs to a consecutive range.

        Args:
            points: Input points.
            batch_size: Batch size.
            instances: Tensor of instance proposals where each proposal is represented by the indices of the points
                belonging to the respective instance.
            instance_batch_indices: Indices indicating which element in :code:`instances` belongs to which instance
                proposal.
            instance_sizes: Size of each instance proposal.
            instance_score_logits: Predicted quality score logits for each instance proposal, if available. If set to
                :code:`None`, equal quality scores for all instance proposals are assumed.

        Returns:
            Instance IDs for each point.

        Shape:
            - :code:`points` :math:`(N, D)`
            - :code:`instances` :math:`(N')`
            - :code:`instance_batch_indices` :math:`(N')`
            - :code:`instance_sizes` :math:`(I)`
            - :code:`instance_score_logits` :math:`(I)`
            - Output: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
            | :math:`N'` = number of points included in the instance proposals
            | :math:`D` = number of input feature channels
            | :math:`I` = number of instance proposals
        """

        if instance_score_logits is None:
            instance_scores = np.ones(len(instance_sizes), dtype=np.float32)
        else:
            instance_scores = torch.nn.functional.sigmoid(instance_score_logits).detach().cpu().numpy()

        instances_np = instances.cpu().numpy()
        instance_sizes_np = instance_sizes.cpu().numpy()
        instance_batch_indices_np = instance_batch_indices.cpu().numpy()

        # non-maximum suppression of predicted instances
        ious = compute_pairwise_ious(instances_np, instance_sizes_np)
        selected_indices = non_max_suppression(
            ious, instance_scores, iou_threshold=self._instance_seg_config.threshold_non_max_suppression
        )

        selected_indices = np.sort(selected_indices)
        instance_sizes_np = instance_sizes_np[selected_indices]
        instances_np = instances_np[np.isin(instance_batch_indices_np, selected_indices)]
        instance_scores = instance_scores[selected_indices]
        instance_batch_indices_np = np.arange(len(instance_sizes_np), dtype=np.int64).repeat(instance_sizes_np)

        # when using multiple instance segmentation heads, the instances detected by the different heads can still
        # overlap, after non-maximum suppression, i.e., points can be assigned to multiple instances
        # such overlaps are resolved here, prefering the instances with higher scores
        if self.instance_embedding_head is not None and self.instance_offset_head is not None:
            instances_np, instance_batch_indices_np, _, selected_indices = resolve_instance_overlaps(
                instances_np, instance_sizes_np, instance_scores
            )
            instance_scores = instance_scores[selected_indices]

        invalid_instance_id = self._invalid_instance_id

        full_instance_ids_np = np.full((len(points),), fill_value=invalid_instance_id, dtype=np.int64)
        full_instance_ids_np[instances_np] = (instance_batch_indices_np + invalid_instance_id + 1,)

        instance_scores_list = None

        if instance_score_logits is not None:
            instance_scores_dict: Dict[int, Dict[int, float]] = {batch_idx: {} for batch_idx in range(batch_size)}

            batch_indices_np = batch_indices.cpu().numpy()

            for instance_idx, instance_score in enumerate(instance_scores):
                instance_id = instance_idx + invalid_instance_id + 1
                instance_mask = np.flatnonzero(full_instance_ids_np == instance_id)
                if len(instance_mask) == 0:
                    continue

                batch_idx = batch_indices_np[instance_mask][0]
                instance_scores_dict[batch_idx][instance_id] = float(instance_score)

            instance_scores_list = [instance_scores_dict[batch_idx] for batch_idx in range(batch_size)]

        return torch.from_numpy(full_instance_ids_np).to(points.device), instance_scores_list

    def _store_predictions(  # pylint: disable=too-many-locals
        self,
        batch_interpolated: Dict[str, Union[List[str], List[torch.Tensor]]],
        dataset_partition: Literal["train", "val", "test", "predict"],
        batch_idx: int,
    ) -> None:
        """
        Merges the predictions and targets for the point cloud tiles in the current batch with those for the previously
        processed point cloud tiles and stores them in the corresponding state arrays.

        Args:
            batch_interpolated: Batch for which the predictions and targets are to be stored.
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            batch_idx: Index of the input batch.
        """
        super()._store_predictions(batch_interpolated, dataset_partition, batch_idx)

        for dataset_id in batch_interpolated["dataset_id"]:
            dataset_id = cast(str, dataset_id)
            if self.prediction_finished[dataset_partition][dataset_id]:
                invalid_instance_id = self._invalid_instance_id

                state_array_instance_segmentation = cast(
                    Dict[str, Dict[str, npt.NDArray]], self.state_array_instance_segmentation
                )

                state_array_instance_segmentation[dataset_partition][dataset_id] = (
                    make_labels_consecutive(  # type: ignore[assignment]
                        state_array_instance_segmentation[dataset_partition][dataset_id],
                        start_id=invalid_instance_id + 1,
                        ignore_id=invalid_instance_id,
                    )
                )
