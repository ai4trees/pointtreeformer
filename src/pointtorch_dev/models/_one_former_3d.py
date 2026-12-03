"""OneFormer3D model for panoptic segmentation."""  # pylint: disable=too-many-lines

__all__ = ["Oneformer3D"]

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, cast

from lightning.pytorch.profilers import Profiler
import numpy as np
import numpy.typing as npt
from pointtorch import PointCloud
from pointtorch.operations.numpy import make_labels_consecutive
import torch

from pointtorch_dev.config import (
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceSegmentationConfig,
    OneFormer3DHeadConfig,
)
from pointtorch_dev.config.backbone_models import BackboneModelConfig
from pointtorch_dev.config.tile_mergers import (
    TileMergerConfig,
    ForAiNetOverlapBasedTileMergerConfig,
    OverlapBasedTileMergerConfig,
    ScoreBasedTileMergerConfig,
)

from ._base_model import BaseModel
from ._instance_segmentation_mixin import InstanceSegmentationMixin
from ._semantic_segmentation_mixin import SemanticSegmentationMixin
from .heads import CoarseClassificationHead, InstanceEmbeddingHead, OneFormer3DHead
from .tile_mergers import ForAiNetOverlapBasedTileMerger, ScoreBasedTileMerger, OverlapBasedTileMerger


class Oneformer3D(  # pylint: disable=too-many-instance-attributes
    BaseModel, InstanceSegmentationMixin, SemanticSegmentationMixin
):
    r"""
    OneFormer3D model for panoptic segmentation.

    Args:
        backbone_model: Configuration of the backbone model.
        class_distribution: Array containing the number of points for each class. The class distribution should
            correspond to the distribution of the model inputs and if the sampling of the model inputs involves any
            over- or undersampling the class distribution should reflect this.
        epochs: Number of training epochs.
        id_to_class: Mapping from numeric semantic class IDs to class names.
        oneformer_3d_head: Configuration of the OneFormer3D model head.
        task: Task for which to train the model. This model only supports :code:`"panoptic_segmentation"`.
        coarse_semantic_segmentation_heads: Configurations of the coarse semantic segmentation heads. Must be specified
            if a treeisoNet-style query initializer is used. Defaults to :code:`None`.
        instance_embedding_head: Configuration of the instance embedding head. Must be specified if a ForestFormer3D
            query initializer is used. Defaults to :code:`None`.
        instance_segmentation_config: Configuration object containing settings specific to the instance segmentation
            task.
        allow_partial_labels: Whether datasets for which only some classes are compatible with a segmentation head
            should be partially included in its loss computation. Defaults to :code:`True`. Only relevant when training
            with heterogenously labeled data.
        labeling_types: Mapping of dataset IDs to semantic labeling types for heterogeneous-label training. Defaults to
            :code:`None`.
        class_distribution_per_labeling_type: Per-labeling-type semantic class distributions for heterogeneous-label
            training. Defaults to :code:`None`.
        class_aggregation_per_labeling_type: Per-labeling-type class aggregations for heterogeneous-label training.
            Defaults to :code:`None`.
        class_to_id_per_labeling_type: Per-labeling-type class-to-ID mappings for heterogeneous-label training. Defaults
            to :code:`None`.
        invalid_instance_id: A target value that marks points not belonging to any instance.
        unlabeled_instance_id: A target value that is ignored in instance segmentation loss and metric computation.
        unlabeled_class_id: A target value that is ignored in semantic segmentation loss and metric computation.
        discard_instance_fragment_threshold: Maximum fraction of points from an instance proposal that may be lost
            after resolving conflicts with already written instances. If more points are lost, the whole instance
            proposal is discarded. Defaults to :code:`None`.
        mask_write_resolution: Strategy for resolving overlapping instance masks within a batch item.
            :code:`"prefer_higher_score"` writes instances in ascending score order so higher-scoring instances are
            written last and can overwrite lower-scoring masks. :code:`"point_probability"` resolves overlaps point-wise
            based on the predicted instance mask probabilities.
        save_intermediate_results_dir: Path of a directory in which intermediate results of the model should be saved as
            files. This option is provided for debugging purposes and disabled by default.
        tile_merger: Merging strategy to be used to merge predicted instances from neighboring tiles. Defaults to
            :code:`None`, which means that a score-based merger is used.
        coarse_instance_masking_head: Name of the coarse semantic segmentation head whose predictions should be used
            when applying :code:`instance_ignore_classes`. If :code:`None`, the main semantic segmentation predictions
            are used.
        instance_ignore_classes: Semantic classes for which predicted instance IDs should be removed after instance
            mask postprocessing.

    Raises:
        ValueError: If :code:`coarse_semantic_seg_heads` is empty and crown top / ForestFormer3D / treeX query
            initialization with :code:`target_classes` != :code:`None` or :code:`terrain_classes` != :code:`None` is
            used.
        ValueError: If :code:`instance_embedding_head` is :code:`None` and ForestFormer3D query initialization is used.
        ValueError: If :code:`coarse_semantic_seg_heads` is empty and TreeisoNet query initialization is used.
        ValueError: If an invalid tile merger is specified.
        ValueError: If :code:`mask_write_resolution` is set to an invalid value.
        ValueError: If :code:`invalid_instance_id` is :code:`None`.
        ValueError: If :code:`discard_instance_fragment_threshold` is set to an invalid value.
        ValueError: If :code:`coarse_instance_masking_head` does not exist or :code:`instance_ignore_classes` contains
            unknown classes.

    For additional keyword arguments, see the documentation of :code:`pointtorch_dev.models.BaseModel`.
    """

    supported_tasks = ["panoptic_segmentation"]

    def __init__(  # pylint: disable=too-many-instance-attributes, too-many-positional-arguments, too-many-arguments, too-many-locals, too-many-branches, too-many-statements
        self,
        backbone_model: BackboneModelConfig,
        class_distribution: npt.NDArray,
        epochs: int,
        id_to_class: Dict[int, str],
        oneformer_3d_head: OneFormer3DHeadConfig,
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        *,
        coarse_semantic_segmentation_heads: Optional[List[CoarseSemanticSegmentationHeadConfig]] = None,
        instance_embedding_head: Optional[InstanceEmbeddingHeadConfig] = None,
        instance_segmentation_config: Optional[InstanceSegmentationConfig] = None,
        allow_partial_labels: bool = True,  # pylint: disable=unused-argument
        labeling_types: Optional[Dict[str, str]] = None,
        class_distribution_per_labeling_type: Optional[Dict[str, npt.NDArray]] = None,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        invalid_instance_id: Optional[int] = -1,
        unlabeled_instance_id: Optional[int] = None,
        unlabeled_class_id: Optional[int] = -1,
        discard_instance_fragment_threshold: Optional[float] = None,
        mask_write_resolution: Literal[  # pylint: disable=unused-argument
            "prefer_higher_score", "point_probability"
        ] = "prefer_higher_score",
        save_intermediate_results_dir: Optional[Union[str, Path]] = None,
        tile_merger: Optional[TileMergerConfig] = None,
        coarse_instance_masking_head: Optional[str] = None,
        instance_ignore_classes: Optional[List[str]] = None,
        profiler: Optional[Profiler] = None,
        **kwargs,
    ):
        super().__init__(
            backbone_model,
            epochs,
            task,
            profiler=profiler,
            save_intermediate_results_dir=save_intermediate_results_dir,
            **kwargs,
        )

        if mask_write_resolution not in ["prefer_higher_score", "point_probability"]:
            raise ValueError(f"Invalid value for mask_write_resolution: {mask_write_resolution}")
        if discard_instance_fragment_threshold is not None and not 0 <= discard_instance_fragment_threshold <= 1:
            raise ValueError(
                "discard_instance_fragment_threshold must be in the range [0, 1] if specified, "
                f"got {discard_instance_fragment_threshold}."
            )

        self.save_hyperparameters(
            ignore=["input_files", "save_input_dir", "save_intermediate_results_dir", "labeling_types"]
        )

        self._instance_seg_config = instance_segmentation_config or InstanceSegmentationConfig()

        if invalid_instance_id is None:
            raise ValueError("Invalid instance ID must be specified for OneFormer3D.")

        self._invalid_instance_id = invalid_instance_id

        tile_mergers = {
            ForAiNetOverlapBasedTileMergerConfig: ForAiNetOverlapBasedTileMerger,
            OverlapBasedTileMergerConfig: OverlapBasedTileMerger,
            ScoreBasedTileMergerConfig: ScoreBasedTileMerger,
        }

        if tile_merger is None:
            tile_merger = ScoreBasedTileMergerConfig()

        tile_merger_config = asdict(tile_merger)

        if type(tile_merger) in tile_mergers:
            tile_merger_config["invalid_instance_id"] = self._invalid_instance_id
            self._tile_merger = tile_mergers[type(tile_merger)](**tile_merger_config)
        else:
            raise ValueError(
                f"Invalid merging strategy '{type(tile_merger)}' for OneFormer3D.\n"
                f"Available strategies: {', '.join([key.__name__ for key in tile_mergers])}."
            )
        self._store_instance_mask_probabilities = False
        if self._save_intermediate_results_dir is not None:
            self._store_instance_mask_probabilities = True
        if isinstance(tile_merger, OverlapBasedTileMergerConfig) and (
            tile_merger.instance_write_resolution == "probability" or tile_merger.use_soft_overlap
        ):
            self._store_instance_mask_probabilities = True

        self._id_to_class = id_to_class
        self._class_to_id = self.class_to_id(id_to_class)
        self._num_classes = len(id_to_class)
        self._class_distribution = class_distribution
        self._labeling_types = labeling_types
        self._min_points_per_instance = oneformer_3d_head.min_points_per_instance
        self._instance_masking_output_name = "semantic_segmentation"
        self._instance_ignore_class_ids: Optional[torch.Tensor] = None

        oneformer_3d_head_config = asdict(oneformer_3d_head)
        oneformer_3d_head_config.pop("query_initializers")

        self.warmup_epochs = oneformer_3d_head_config.pop("warmup_epochs", 0)

        self.coarse_semantic_seg_heads = torch.nn.ModuleDict()
        self.instance_embedding_head: Optional[InstanceEmbeddingHead] = None

        if coarse_semantic_segmentation_heads is not None and len(coarse_semantic_segmentation_heads) == 0:
            coarse_semantic_segmentation_heads = None

        for query_initializer_config in oneformer_3d_head.query_initializers:
            if query_initializer_config.type not in ["crown_top", "forest_former_3d", "treeiso_net", "tree_x"]:
                continue

            if (
                coarse_semantic_segmentation_heads is None
                and query_initializer_config.type in ["crown_top", "forest_former_3d", "tree_x"]
                and (
                    query_initializer_config.target_classes is not None
                    or getattr(query_initializer_config, "terrain_classes", None) is not None
                )
            ):
                raise ValueError(
                    f"Target or terrain classes were specified for the {query_initializer_config.type} query "
                    + "initializer but no coarse segmentation heads were specified."
                )
            if coarse_semantic_segmentation_heads is None and query_initializer_config.type == "treeiso_net":
                raise ValueError("Coarse segmentation heads must be specified for treeisoNet query initialization.")

            break

        coarse_id_to_class: Optional[Dict[str, Dict[int, str]]] = None
        coarse_class_to_id: Optional[Dict[str, Dict[str, int]]] = None
        if coarse_semantic_segmentation_heads is not None:
            coarse_id_to_class = {}
            coarse_class_to_id = {}
            for head_config in coarse_semantic_segmentation_heads:
                head_config_dict = asdict(head_config)
                head_name = head_config_dict.pop("name")
                coarse_head = CoarseClassificationHead(
                    self.backbone_model.output_channels(),
                    allow_partial_labels=allow_partial_labels,
                    class_to_id=self._class_to_id,
                    class_distribution=class_distribution,
                    class_distribution_per_labeling_type=class_distribution_per_labeling_type,
                    class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                    class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                    unlabeled_class_id=unlabeled_class_id,
                    **head_config_dict,
                )
                self.coarse_semantic_seg_heads[head_name] = coarse_head
                coarse_id_to_class[head_name] = coarse_head.id_to_class()
                coarse_class_to_id[head_name] = coarse_head.class_to_id()

        if instance_ignore_classes is not None:
            masking_class_to_id = self._class_to_id
            if coarse_instance_masking_head is not None:
                if coarse_instance_masking_head not in self.coarse_semantic_seg_heads:
                    raise ValueError(
                        "Instances were configured to be filtered using the coarse semantic segmentation results from "
                        + f"the head {coarse_instance_masking_head} but no such head exists."
                    )
                self._instance_masking_output_name = f"semantic_segmentation_{coarse_instance_masking_head}"
                masking_class_to_id = cast(
                    CoarseClassificationHead,
                    self.coarse_semantic_seg_heads[coarse_instance_masking_head],
                ).class_to_id()

            missing_classes = [
                class_name for class_name in instance_ignore_classes if class_name not in masking_class_to_id
            ]
            if len(missing_classes) > 0:
                raise ValueError(f"Unknown instance ignore classes: {', '.join(missing_classes)}.")
            self._instance_ignore_class_ids = torch.tensor(
                [masking_class_to_id[class_name] for class_name in instance_ignore_classes],
                dtype=torch.long,
            )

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
                invalid_instance_id=self._invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                **asdict(instance_embedding_head),
            )
            break

        self.oneformer_3d_head = OneFormer3DHead(
            input_channels=self.backbone_model.output_channels(),
            class_to_id=self._class_to_id,
            query_initializers=oneformer_3d_head.query_initializers,
            class_distribution=class_distribution,
            invalid_instance_id=self._invalid_instance_id,
            coarse_class_to_id=coarse_class_to_id,
            allow_partial_labels=allow_partial_labels,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=unlabeled_class_id,
            unlabeled_instance_id=unlabeled_instance_id,
            **oneformer_3d_head_config,
        )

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

        detection_matching_method = self._instance_seg_config.detection_metric_matching_method
        segmentation_matching_method = self._instance_seg_config.segmentation_metric_matching_method

        for state_config in self.instance_segmentation_state(self._invalid_instance_id):
            self.add_state_array(**state_config)

        if self._store_instance_mask_probabilities:
            self.add_state_array("instance_probabilities", default=0.0, dtype=np.float32)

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

        self.add_state_dict("instance_scores")

        for state_dict_key in self._tile_merger.additional_state_dicts():
            if state_dict_key not in self._state_dict_config:
                self.add_state_dict(state_dict_key)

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
        buffer_mask: Optional[torch.Tensor],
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
                Only provided if a buffer region exists.

        Returns: A dictionary containing the model predictions with the following keys:
            - :code:`"oneformer_3d"`: Dictionary containing the outputs of the OneFormer3D head
            - :code:`"semantic_segmentation"`: Semantic segmentation logits
            - :code:`"semantic_segmentation_target"`: Remapped semantic segmentation labels, if heterogenous labels are
              provided in :code:`batch`.
            - :code:`"semantic_segmentation_<head_name>"`: Coarse semantic segmentation logits for each
              configured coarse head.
            - :code:`"semantic_segmentation_<head_name>_target"`: Coarse semantic segmentation target labels for
              each configured coarse head, if labels are provided in :code:`batch`.
            - :code:`"instance_embeddings"`: Instance embedding vectors, if ForestFormer3D query initializer is used.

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

        output: Dict[str, Union[torch.Tensor, Dict[str, Any]]] = {}
        labeling_types = self._labeling_types_for_batch(batch, labeling_types=self._labeling_types)

        if "semantic_segmentation_target" in batch:
            output["semantic_segmentation_target"] = self.oneformer_3d_head.remap_target(
                cast(torch.Tensor, batch["semantic_segmentation_target"]),
                batch_indices,
                labeling_types=labeling_types,
            )

        semantic_labels = {}
        for head_name, coarse_head in self.coarse_semantic_seg_heads.items():
            output[f"semantic_segmentation_{head_name}"] = coarse_head(backbone_features)

            semantic_labels[head_name] = torch.argmax(
                cast(torch.Tensor, output[f"semantic_segmentation_{head_name}"]), dim=-1
            )

            if "semantic_segmentation_target" in batch:
                output[f"semantic_segmentation_{head_name}_target"] = cast(
                    CoarseClassificationHead, coarse_head
                ).remap_target(
                    batch["semantic_segmentation_target"],
                    batch_indices=batch_indices,
                    labeling_types=labeling_types,
                )

        if self.instance_embedding_head is not None:
            output["instance_embeddings"] = self.instance_embedding_head(backbone_features)

        if not (self.training and self._is_in_warmup):
            output["oneformer_3d"] = self.oneformer_3d_head(
                points,
                backbone_features,
                batch_indices,
                point_cloud_sizes,
                instance_embeddings=output.get("instance_embeddings"),
                semantic_labels=semantic_labels if len(semantic_labels) > 0 else None,
            )
            output["semantic_segmentation"] = output["oneformer_3d"]["semantic_segmentation"]  # type: ignore[index]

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

    def postprocess_predictions(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        batch: Dict[str, Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Dict[str, Any]:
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
            - :code:`"instance_probabilities"`: Per-point probabilities of the written instances, if required for tile
              merging or intermediate-result export
            - :code:`"coarse_semantic_segmentation_target_not_selected"`: Coarse semantic segmentation labels for points
              not selected as model input, if semantic segmentation labels are provided in :code:`batch`

        Shape:
            - Output:
                - :code:`instance_segmentation`: :math:`(N)`
                - :code:`instance_scores`: :math:`(I)`
                - :code:`instance_probabilities`: :math:`(N)`
                - :code:`coarse_semantic_segmentation_target_not_selected`: :math:`(N')`

            | where
            |
            | :math:`N` = number of points
            | :math:`N'` = number of points not selected as model input
            | :math:`I` = number of instances
        """
        stage = getattr(self.trainer.state.stage, "value")

        labeling_types = self._labeling_types_for_batch(batch, labeling_types=self._labeling_types)

        semantic_target_not_selected = cast(
            Optional[torch.Tensor], batch.get("semantic_segmentation_target_not_selected")
        )
        if "semantic_segmentation_target_not_selected" in batch:
            batch["semantic_segmentation_target_not_selected"] = self.oneformer_3d_head.remap_target(
                cast(torch.Tensor, semantic_target_not_selected),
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

        # the following steps should be only applied when the Oneformer3D head is active and are skipped during
        # pre-training
        if self._is_in_warmup and stage == "train":
            return batch

        batch["semantic_segmentation"] = torch.argmax(batch["semantic_segmentation"], dim=-1).to(torch.long)
        return_mask_probabilities = (
            self.hparams["mask_write_resolution"] == "point_probability" or self._store_instance_mask_probabilities
        )

        with self._profiler.profile("instance_mask_postprocessing"):
            instance_masks, instance_scores, selected_query_indices, instance_mask_probabilities, query_scores = (
                self.oneformer_3d_head.get_instance_proposals(
                    batch["oneformer_3d"],
                    batch["batch_indices"],
                    return_mask_probabilities=return_mask_probabilities,
                    return_query_scores=self._save_intermediate_results_dir is not None,
                )
            )

            self.save_instance_mask_intermediate_results(
                batch,
                instance_masks,
                instance_scores,
                instance_mask_probabilities,
                selected_query_indices,
                query_scores,
                self.dataset_partition(dataloader_idx=dataloader_idx),
                batch_idx,
            )

            instance_ids = torch.full(
                (len(batch["points"]),),
                fill_value=self._invalid_instance_id,
                dtype=torch.long,
                device=batch["points"].device,
            )

            batch_size = len(batch["point_cloud_sizes"])
            instance_scores_dict: Dict[int, Dict[int, float]] = {batch_idx: {} for batch_idx in range(batch_size)}
            discard_instance_fragment_threshold = self.hparams["discard_instance_fragment_threshold"]
            min_remaining_instance_fraction = (
                None if discard_instance_fragment_threshold is None else 1 - discard_instance_fragment_threshold
            )

            best_instance_probabilities = None
            if self.hparams["mask_write_resolution"] == "point_probability" or self._store_instance_mask_probabilities:
                best_instance_probabilities = torch.full(
                    (len(batch["points"]),), fill_value=-1, dtype=batch["points"].dtype, device=batch["points"].device
                )

            instance_offset = 0

            for instance_batch_idx in range(batch_size):
                batch_mask_indices = torch.nonzero(batch["batch_indices"] == instance_batch_idx).flatten()
                for local_instance_idx in torch.argsort(
                    instance_scores[instance_batch_idx], stable=True, descending=True
                ):
                    local_instance_idx = int(local_instance_idx.item())
                    instance_id = self._invalid_instance_id + 1 + instance_offset + local_instance_idx

                    instance_score = instance_scores[instance_batch_idx][local_instance_idx].item()
                    local_instance_mask = instance_masks[instance_batch_idx][local_instance_idx]
                    instance_proposal = batch_mask_indices[local_instance_mask]

                    if best_instance_probabilities is not None:
                        instance_point_probabilities = cast(
                            torch.Tensor, instance_mask_probabilities[instance_batch_idx]
                        )[local_instance_idx][local_instance_mask]

                    if self.hparams["mask_write_resolution"] == "point_probability":
                        best_instance_probabilities = cast(torch.Tensor, best_instance_probabilities)
                        instance_point_probabilities = cast(
                            torch.Tensor,
                            instance_point_probabilities,  # pylint: disable=possibly-used-before-assignment
                        )
                        update_mask = instance_point_probabilities > best_instance_probabilities[instance_proposal]
                        if (
                            update_mask.sum() == 0
                            or min_remaining_instance_fraction is not None
                            and update_mask.sum() < len(instance_proposal) * min_remaining_instance_fraction
                        ):
                            continue
                        update_indices = instance_proposal[update_mask]
                        instance_ids[update_indices] = instance_id
                        best_instance_probabilities[update_indices] = instance_point_probabilities[update_mask].to(
                            best_instance_probabilities.dtype
                        )
                    else:
                        update_mask = instance_ids[instance_proposal] == self._invalid_instance_id
                        if (
                            update_mask.sum() == 0
                            or min_remaining_instance_fraction is not None
                            and update_mask.sum() < len(instance_proposal) * min_remaining_instance_fraction
                        ):
                            continue

                        update_indices = instance_proposal[update_mask]
                        instance_ids[update_indices] = instance_id
                        if best_instance_probabilities is not None:
                            best_instance_probabilities[update_indices] = instance_point_probabilities[update_mask].to(
                                best_instance_probabilities.dtype
                            )
                    instance_scores_dict[instance_batch_idx][instance_id] = instance_score

                instance_offset += len(instance_scores[instance_batch_idx])

            instance_ids, instance_scores_dict, best_instance_probabilities = (
                self._filter_instances_with_semantic_labels(
                    batch,
                    instance_ids,
                    instance_scores_dict,
                    best_instance_probabilities,
                )
            )
            batch["instance_segmentation"] = instance_ids
            if self._store_instance_mask_probabilities:
                batch["instance_probabilities"] = best_instance_probabilities
            batch["instance_scores"] = [instance_scores_dict[batch_idx] for batch_idx in range(batch_size)]

        return batch

    def _filter_instances_with_semantic_labels(
        self,
        batch: Dict[str, Any],
        instance_ids: torch.Tensor,
        instance_scores_dict: Dict[int, Dict[int, float]],
        best_instance_probabilities: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[int, Dict[int, float]], Optional[torch.Tensor]]:
        """
        Filters instance masks based on semantic labels.

        Args:
            batch: Batch dictionary containing semantic predictions and batch indices.
            instance_ids: Predicted instance IDs for all points.
            instance_scores_dict: Per-batch mapping from predicted instance IDs to their scores.
            best_instance_probabilities: Per-point probabilities of the written instances, if tracked.

        Returns:
            Tuple with the following elements:
            - Filtered instance IDs.
            - Filtered per-batch instance score dictionaries.
            - Filtered per-point instance probabilities, if provided.

        Shape:
            - :attr:`instance_ids`: :math:`(N)`
            - :attr:`best_instance_probabilities`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """
        if self._instance_ignore_class_ids is None:
            return instance_ids, instance_scores_dict, best_instance_probabilities

        instance_ignore_mask = torch.isin(
            cast(torch.Tensor, batch[self._instance_masking_output_name]),
            self._instance_ignore_class_ids.to(device=instance_ids.device),
        )
        instance_ids[instance_ignore_mask] = self._invalid_instance_id
        if best_instance_probabilities is not None:
            best_instance_probabilities[instance_ignore_mask] = -1

        remaining_instance_ids = set(instance_ids[instance_ids != self._invalid_instance_id].cpu().tolist())
        for instance_batch_idx in range(len(batch["point_cloud_sizes"])):
            instance_scores_dict[instance_batch_idx] = {
                instance_id: instance_score
                for instance_id, instance_score in instance_scores_dict[instance_batch_idx].items()
                if instance_id in remaining_instance_ids
            }

        return instance_ids, instance_scores_dict, best_instance_probabilities

    def _store_predictions(  # pylint: disable=too-many-locals
        self,
        batch_interpolated: Dict[str, Union[List[str], List[torch.Tensor]]],
        dataset_partition: Literal["train", "val", "test", "predict"],
        batch_idx: int,
    ) -> None:
        """
        Merges the predictions and targets for the point cloud tiles in the current batch with those for the previously
        processed point cloud tiles and stores them in the corresponding state arrays. Once all tiles of a point cloud
        have been processed, instances with fewer than :code:`self.oneformer_3d_head.min_points_per_instance` points
        are discarded, the remaining instance IDs are made consecutive, and the instance scores are remapped to the new
        instance IDs.

        Args:
            batch_interpolated: Batch for which the predictions and targets are to be stored.
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            batch_idx: Index of the input batch.
        """

        super()._store_predictions(batch_interpolated, dataset_partition, batch_idx)

        for dataset_id in np.unique(batch_interpolated["dataset_id"]):
            dataset_id = cast(str, dataset_id)
            if self.prediction_finished[dataset_partition][dataset_id]:
                invalid_instance_id = self._invalid_instance_id

                state_array_instance_segmentation = cast(
                    Dict[str, Dict[str, npt.NDArray]], self.state_array_instance_segmentation
                )
                state_dict_instance_scores = cast(
                    Dict[str, Dict[str, Dict[int, float]]], self.state_dict_instance_scores
                )

                instance_ids = self.discard_small_instances(
                    state_array_instance_segmentation[dataset_partition][dataset_id]
                )
                consecutive_instance_ids: npt.NDArray = make_labels_consecutive(  # type: ignore[assignment]
                    instance_ids, start_id=invalid_instance_id + 1, ignore_id=invalid_instance_id
                )

                # the instance scores are keyed by instance ID, so they have to be remapped to the new instance IDs and
                # the scores of instances that are no longer contained in the instance IDs have to be removed
                valid_instance_mask = instance_ids != invalid_instance_id
                old_instance_ids, first_point_indices = np.unique(instance_ids[valid_instance_mask], return_index=True)
                new_instance_ids = consecutive_instance_ids[valid_instance_mask][first_point_indices]
                instance_scores = state_dict_instance_scores[dataset_partition][dataset_id]
                state_dict_instance_scores[dataset_partition][dataset_id] = {
                    int(new_instance_id): instance_scores[int(old_instance_id)]
                    for old_instance_id, new_instance_id in zip(old_instance_ids, new_instance_ids)
                    if int(old_instance_id) in instance_scores
                }

                state_array_instance_segmentation[dataset_partition][dataset_id] = consecutive_instance_ids

    def discard_small_instances(
        self,
        instance_ids: npt.NDArray,
    ):
        """
        Discards instance masks with fewer than :code:`self.oneformer_3d_head.min_points_per_instance`.

        Args:
            instance_ids: Instance IDs to be filtered.

        Returns:
            Filtered instance IDs.

        Shape:
            - :attr:`instance_ids`: :math:`(N)`
            - Output: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """

        valid_instance_mask = instance_ids != self._invalid_instance_id
        if valid_instance_mask.any():
            valid_instance_ids = instance_ids[valid_instance_mask]
            unique_instance_ids, instance_sizes = np.unique(
                valid_instance_ids,
                return_counts=True,
            )
            small_instances = unique_instance_ids[instance_sizes < self._min_points_per_instance]

            instance_ids[np.isin(instance_ids, small_instances)] = self._invalid_instance_id

        return instance_ids

    def save_instance_mask_intermediate_results(  # pylint: disable=too-many-positional-arguments, too-many-locals, too-many-statements
        self,
        batch: Dict[str, Any],
        instance_masks: List[torch.Tensor],
        instance_scores: List[torch.Tensor],
        instance_mask_probabilities: List[Optional[torch.Tensor]],
        selected_query_indices: List[torch.Tensor],
        query_scores: List[Optional[torch.Tensor]],
        dataset_partition: Literal["train", "val", "test", "predict"],
        batch_idx: int,
        output_format: str = "ply",
    ):
        """
        Saves intermediate results of the instance mask generation. This method is mainly intended to be used for
        debugging purposes.

        Args:
            batch: Dictionary containing the model inputs and outputs for the current batch.
            instance_masks: List of point-wise instance masks for each batch item.
            instance_scores: Quality scores of the instance masks for each batch item.
            instance_mask_probabilities: Probabilistic instance masks output by the model.
            selected_query_indices: Indices of the instance queres that produced the instance proposals and masks.
            query_scores: Predicted query scores for all instance queries, including discarded ones.
            dataset_partition: Subset the current batch belongs to: :code:`"train"` | :code:`"val"` | :code:`"test"` |
                :code:`"predict"`.
            batch_idx: Index of the current batch.
            output_format: Output file format.

        Shape:
            - :attr:`instance_masks`: List with elements of shape :math:`(I_i, N_i)`
            - :attr:`instance_scores`: List with elements of shape :math:`(I_i)`
            - :attr:`instance_mask_probabilities`: List of elements with shape :math:`(I_i, N_i)`
            - :attr:`selected_query_indices`: List of elements of shape :math:`(I_i)`
            - :attr:`query_scores`: List of elements of shape :math:`(Q_i)`

            | where
            |
            | :math:`N_i` = number of points in the i-th batch item
            | :math:`I_i` = number of instances in the i-th batch item
        """

        if self._save_intermediate_results_dir is None:
            return

        dataset_ids = batch["dataset_id"]
        xyz = batch["points"][:, :3].cpu().numpy()
        point_to_voxel = batch["oneformer_3d"]["point_to_voxel"].cpu().numpy()

        batch_size = len(dataset_ids)
        batch_indices = batch["batch_indices"].cpu().numpy()
        batch_indices_voxel = batch_indices[point_to_voxel]
        point_cloud_boundaries = np.cumsum(batch["point_cloud_sizes"].cpu().numpy())

        point_to_voxel_per_batch_item = []

        for idx in range(batch_size):
            offset = 0 if idx == 0 else point_cloud_boundaries[idx - 1]
            point_to_voxel_per_batch_item.append(point_to_voxel[batch_indices_voxel == idx] - offset)

        num_queries_per_initializer = batch["oneformer_3d"]["num_queries_per_initializer"]

        # all query indices on voxel level
        voxel_query_indices = batch["oneformer_3d"]["voxel_query_indices"]
        # query indices on point level
        point_query_indices = [
            point_to_voxel_per_batch_item[idx][query_indices.cpu().numpy()]
            for idx, query_indices in enumerate(voxel_query_indices)
        ]
        selected_point_query_indices = [
            query_indices[selected_query_indices[idx].cpu().numpy()]
            for idx, query_indices in enumerate(point_query_indices)
        ]
        instance_offsets = np.cumsum([0] + [len(scores) for scores in instance_scores[:-1]])

        for tile_idx in np.unique(batch_indices):
            batch_item_mask = np.flatnonzero(batch_indices == tile_idx)

            point_cloud = PointCloud(xyz[batch_item_mask], columns=["x", "y", "z"])
            point_cloud["point_indices"] = batch["indices"].cpu().numpy()[batch_item_mask]
            for column in [
                "instance_segmentation_target",
                "semantic_segmentation_target",
                "is_in_center",
                "is_in_overlap",
                "is_in_buffer",
            ]:
                if column in batch:
                    point_cloud[column] = batch[column].cpu().numpy()[batch_item_mask]

            for dim in range(batch["instance_embeddings"].shape[1]):
                point_cloud[f"instance_embedding_{dim}"] = (
                    batch["instance_embeddings"].cpu().numpy().astype(np.float32)[batch_item_mask, dim]
                )

            point_cloud["is_query"] = np.full(len(point_cloud), fill_value=-1, dtype=np.int32)
            query_type = np.full(len(point_query_indices[tile_idx]), fill_value=-1, dtype=np.int32)

            start_idx = 0
            for query_initializer_idx, num_queries in enumerate(num_queries_per_initializer[tile_idx].values()):
                query_type[start_idx : start_idx + num_queries] = query_initializer_idx
                start_idx += num_queries

            query_type_full = np.full(len(point_cloud), fill_value=-1, dtype=np.int32)
            query_type_full[point_query_indices[tile_idx]] = query_type
            point_cloud["query_type"] = query_type_full

            instance_queries_point_cloud = PointCloud(
                xyz[batch_item_mask][point_query_indices[tile_idx]], columns=["x", "y", "z"]
            )
            instance_queries_point_cloud["point_idx"] = point_query_indices[tile_idx]
            instance_queries_point_cloud["query_type"] = query_type
            instance_queries_point_cloud["instance_id"] = np.full(
                len(instance_queries_point_cloud), fill_value=-1, dtype=np.int32
            )
            if query_scores is not None:
                instance_queries_point_cloud["instance_score"] = query_scores[tile_idx].cpu().numpy()
            query_col_idx = cast(int, point_cloud.columns.get_loc("is_query"))
            instance_id_col_idx = cast(int, instance_queries_point_cloud.columns.get_loc("instance_id"))
            instance_score_col_idx = cast(int, instance_queries_point_cloud.columns.get_loc("instance_score"))

            sorting_indices = np.argsort(instance_scores[tile_idx].detach().cpu().numpy(), kind="stable")
            for local_instance_idx in sorting_indices:
                local_instance_idx = int(local_instance_idx)
                instance_score = instance_scores[tile_idx][local_instance_idx]
                instance_id = self._invalid_instance_id + 1 + instance_offsets[tile_idx] + local_instance_idx
                instance_mask = instance_masks[tile_idx][local_instance_idx].cpu().numpy().astype(np.uint8)

                point_cloud[f"instance_{instance_id}_{instance_score.item():.2f}"] = instance_mask
                point_cloud = point_cloud.copy()
                if instance_mask_probabilities[tile_idx] is not None:
                    point_cloud[f"instance_{instance_id}_{instance_score.item():.2f}_prob"] = (
                        instance_mask_probabilities[tile_idx].cpu().numpy()[local_instance_idx]
                    )
                query_point_idx = selected_point_query_indices[tile_idx][local_instance_idx]
                point_cloud.iat[query_point_idx, query_col_idx] = instance_id

                query_idx = int(selected_query_indices[tile_idx][local_instance_idx])
                instance_queries_point_cloud.iat[query_idx, instance_id_col_idx] = instance_id
                instance_queries_point_cloud.iat[query_idx, instance_score_col_idx] = instance_score.item()

            base_path = (
                Path(self._save_intermediate_results_dir)
                / "instance_proposals"
                / dataset_partition
                / dataset_ids[tile_idx]
            )

            point_cloud_path = base_path / f"tile_{batch_idx}_{tile_idx}.{output_format}"
            point_cloud_path.parent.mkdir(exist_ok=True, parents=True)
            point_cloud.to(point_cloud_path)

            instance_queries_path = base_path / f"queries_{batch_idx}_{tile_idx}.{output_format}"
            instance_queries_path.parent.mkdir(exist_ok=True, parents=True)
            instance_queries_point_cloud.to(instance_queries_path)
