"""Pytorch lightning module for panoptic segmentation deep learning models."""  # pylint: disable=too-many-lines

__all__ = ["PanopticSegmentationModel"]

import os
from dataclasses import asdict
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, cast

import numpy
from lightning.pytorch import LightningModule
from pointtorch import PointCloud
from pointtorch.operations.numpy import (
    compute_pairwise_ious,
    make_labels_consecutive,
    non_max_suppression,
    resolve_instance_overlaps,
)
from pointtorch.operations.torch import knn_search
from timm.scheduler import CosineLRScheduler
from timm.scheduler.scheduler import Scheduler as TimmScheduler
import torch
from torchmetrics import Metric
from torchmetrics import MetricCollection

from pointtorch_dev.config import (
    BackboneModelConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceOffsetHeadConfig,
    InstanceSegmentationConfig,
    OneFormer3DHeadConfig,
    ScoreNetConfig,
    SemanticSegmentationHeadConfig,
)
from pointtorch_dev.dataloading import merge_tiles
from pointtorch_dev.losses.instance_segmentation import ScoreNetLoss
from pointtorch_dev.metrics.instance_segmentation import (
    InstanceDetectionF1Score,
    InstanceDetectionPrecision,
    InstanceDetectionRecall,
    InstanceSegmentationMeanIoU,
    InstanceSegmentationMeanPrecision,
    InstanceSegmentationMeanRecall,
)
from pointtorch_dev.metrics.semantic_segmentation import (
    MultiClassJaccardIndex,
    MultiClassPrecision,
    MultiClassRecall,
)

from .heads import (
    ClassificationHead,
    CoarseClassificationHead,
    InstanceEmbeddingHead,
    InstanceOffsetHead,
    OneFormer3DHead,
)
from ._point_transformer_v3 import PointTransformerV3
from ._score_net import ScoreNet
from ._u_net import UNet

# pylint: disable=unused-argument


class PanopticSegmentationModel(LightningModule):  # pylint: disable=too-many-instance-attributes
    r"""
    Pytorch lightning module for panoptic segmentation tasks.

    Args:
        task: Task for which to train the model: `"panoptic_segmentation"` | `"semantic_segmentation"` |
            `"instance_segmentation"`.
        epochs: Number of training epochs.
        backbone_model: Configuration of the backbone model.
        semantic_segmentation_head: Configuration of the semantic segmentation model head.
        coarse_semantic_seg_head: Configuration of the coarse semantic segmentation model head. Defaults to
            :code:`None`, which means that no such model head is used.
        instance_embedding_head: Configuration of an instance segmentation model head that predicts instance embeddings.
            Defaults to :code:`None`, which means that no such model head is used.
        instance_offset_head: Configuration of an instance segmentation model head that predicts offset vectors towards
            the instance centers. Defaults to :code:`None`, which means that no such model head is used.
        score_net: Configuration of the ScoreNet module for predicting quality scores of the predicted instances.
            Defaults to :code:`None`, which means that no such module is created.
        save_input_dir: Path of a directory in which the model inputs should be saved as files. This option is provided
            for debugging purposes and disabled by default.
        learning_rate: Learning rate. Defaults to :math:`10^{-4}`.
        learning_rate_scheduler: Type of learning rate scheduler to use: `"cosine_annealing"` | :code:`None`. Defaults
            to :code:`None`, which means that no learning rate scheduler is used.
        learning_rate_scheduler_min_lr: Minimum learning rate in case a learning rate scheduler is used. Defaults to 0.
        learning_rate_scheduler_warmup: Number of warmup epochs in case a learning rate scheduler is used. Defaults to
            0.
        log_metrics_per_file: Whether the evaluation metrics for individual point cloud files should be logged. If set
            to :code:`False`, only the evaluation metrics aggregated over the entire training or validation set are
            logged. Defaults to :code:`False`.
        instance_segmentation_config: Configuration object containing settings specific to the instance segmentation
            task. Defaults to :code:`None`.
        id_to_class: Mapping from numeric semantic class IDs to class names. Defaults to :code:`None`. Must not be
            :code:`None` if :code:`task` is set to :code:`semantic_segmentation` or :code:`panoptic_segmentation`.
        class_distribution: Array containing the number of points for each class. Defaults to :code:`None`. Must not be
            :code:`None`, if :code:`task` is set to :code:`semantic_segmentation` or :code:`panoptic_segmentation`.
        sampling_class_weight: Weighting scheme used for sampling of model inputs: :code:`"unweighted"` |
            :code:`"linear"` | :code:`"square_root"`. Defaults to :code:`square_root`.
        seed: Integer seed to be used for seeding random processes. Defaults to :code:`None`, which means that random
            processes are not seeded.

    Raises:
        ValueError:
            | If :code:`task` is set to :code:`semantic_segmentation` or :code:`panoptic_segmentation` and
              :code:`id_to_class` is :code:`None` or :code:`class_distribution` is :code:`None`.
            | If :code:`task` is set to :code:`instance_segmentation` or :code:`panoptic_segmentation` and
              both :code:`instance_embedding_head` and :code:`instance_offset_head` are :code:`None`.
    """

    def __init__(  # pylint: disable=too-many-instance-attributes, too-many-arguments, too-many-branches, too-many-statements, too-many-locals
        self,
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        epochs: int,
        backbone_model: BackboneModelConfig,
        *,
        semantic_segmentation_head: Optional[SemanticSegmentationHeadConfig] = None,
        coarse_semantic_segmentation_head: Optional[CoarseSemanticSegmentationHeadConfig] = None,
        instance_embedding_head: Optional[InstanceEmbeddingHeadConfig] = None,
        instance_offset_head: Optional[InstanceOffsetHeadConfig] = None,
        score_net: Optional[ScoreNetConfig] = None,
        oneformer_3d_head: Optional[OneFormer3DHeadConfig] = None,
        save_input_dir: Optional[str] = None,
        learning_rate: float = 0.0001,
        learning_rate_scheduler: Optional[Literal["cosine_annealing"]] = None,
        learning_rate_scheduler_min_lr: float = 0.0,
        learning_rate_scheduler_warmup: int = 0,
        log_metrics_per_file: bool = False,
        instance_segmentation_config: Optional[InstanceSegmentationConfig] = None,
        id_to_class: Optional[Dict[int, str]] = None,
        class_distribution: Optional[numpy.ndarray] = None,
        sampling_class_weight: Literal["unweighted", "linear", "square_root"] = "square_root",
        metrics_device: str = "cpu",
        seed: Optional[int] = None,
    ):

        super().__init__()

        self.save_hyperparameters()

        self._base_seed = seed
        self.metrics_device = metrics_device
        self._id_to_class = id_to_class
        self._class_to_id: Optional[Dict[str, int]]
        if id_to_class is not None:
            self._class_to_id = {class_name: class_id for class_id, class_name in id_to_class.items()}
            self._num_classes = len(id_to_class)
        else:
            if task in ["semantic_segmentation", "panoptic_segmentation"]:
                raise ValueError("id_to_class must be specified for semantic segmentation tasks.")
            self._class_to_id = None
            self._num_classes = -1

        if instance_segmentation_config is not None:
            self._instance_seg_config = instance_segmentation_config
        else:
            self._instance_seg_config = InstanceSegmentationConfig()

        backbone_architectures = {
            "u_net": UNet,
            "point_transformer_v3": PointTransformerV3,
        }

        backbone_config = asdict(backbone_model)
        self.input_columns = backbone_config["input_columns"]
        self._backbone_architecture = backbone_config.pop("architecture")
        self.backbone_model = backbone_architectures[self._backbone_architecture](**backbone_config)

        # Task-specific model heads
        self.semantic_seg_head: Optional[torch.nn.Module] = None
        self.coarse_semantic_seg_head: Optional[torch.nn.Module] = None
        self.instance_offset_head: Optional[torch.nn.Module] = None
        self.instance_embedding_head: Optional[torch.nn.Module] = None
        self.oneformer_3d_head: Optional[torch.nn.Module] = None

        # ScoreNet for instance segmentation tasks
        self.score_net: Optional[torch.nn.Module] = None
        self.score_net_loss: Optional[torch.nn.Module] = None
        self._score_net_loss_weight = asdict(score_net).pop("loss_weight", 1.0) if score_net is not None else 1.0

        if (
            task in ["sematic_segmentation", "instance_segmentation", "panoptic_segmentation"]
            and oneformer_3d_head is not None
        ):
            if instance_embedding_head is not None or instance_offset_head is not None:
                raise ValueError(
                    "Instance embedding head and instance offset heads cannot be used in combination "
                    "with the OneFormer3D head."
                )

            self.oneformer_3d_head = OneFormer3DHead(
                input_channels=self.backbone_model.output_channels(),
                num_classes=self._num_classes,
                class_distribution=class_distribution,
                invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                **asdict(oneformer_3d_head),
            )

        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            if class_distribution is None:
                raise ValueError("Class distribution must be specified for semantic segmentation tasks.")

            if oneformer_3d_head is None:
                if semantic_segmentation_head is None:
                    semantic_segmentation_head = SemanticSegmentationHeadConfig()
                self.semantic_seg_head = ClassificationHead(
                    input_channels=self.backbone_model.output_channels(),
                    num_classes=len(self._class_to_id),  # type: ignore[arg-type]
                    class_distribution=class_distribution,
                    sampling_class_weight=sampling_class_weight,
                    **(asdict(semantic_segmentation_head)),
                )
            if coarse_semantic_segmentation_head is not None or (
                oneformer_3d_head is not None and oneformer_3d_head.query_initializer_config.type == "forest_former_3d"
            ):
                if coarse_semantic_segmentation_head is not None and oneformer_3d_head is not None:
                    raise ValueError("Coarse semantic segmentation head and OneFormer3D head cannot be used together.")
                if coarse_semantic_segmentation_head is not None:
                    head_config = coarse_semantic_segmentation_head
                else:
                    head_config = cast(
                        OneFormer3DHeadConfig, oneformer_3d_head
                    ).query_initializer_config.semantic_masking_head
                    if not isinstance(head_config, CoarseSemanticSegmentationHeadConfig):
                        head_config = CoarseSemanticSegmentationHeadConfig(**head_config)

                self.coarse_semantic_seg_head = CoarseClassificationHead(
                    self._num_classes if self.oneformer_3d_head is None else self.backbone_model.output_channels(),
                    class_to_id=self._class_to_id,  # type: ignore[arg-type]
                    class_distribution=class_distribution,
                    sampling_class_weight=sampling_class_weight,
                    **asdict(head_config),
                )

        if task in ["instance_segmentation", "panoptic_segmentation"]:
            if instance_offset_head is None and instance_embedding_head is None and oneformer_3d_head is None:
                raise ValueError(
                    "At least one instance segmentation head must be specified for instance segmentation tasks."
                )

            if task == "panoptic_segmentation":
                if self._instance_seg_config.use_coarse_segmentation_for_instance_masking:
                    if self.coarse_semantic_seg_head is None:
                        raise ValueError(
                            "The instance segmentation heads were configured to use the coarse semantic"
                            + "segmentation results but no coarse semantic segmentation head exists."
                        )
                    class_to_id: Optional[Dict[str, int]] = {
                        class_name: class_id
                        for class_id, class_name in self.coarse_semantic_seg_head.id_to_class().items()
                    }
                else:
                    class_to_id = self._class_to_id
            else:
                class_to_id = None

            if instance_embedding_head is not None or (
                oneformer_3d_head is not None and oneformer_3d_head.query_initializer_config.type == "forest_former_3d"
            ):
                if instance_embedding_head is not None:
                    embedding_head_config = instance_embedding_head
                else:
                    embedding_head_config = cast(
                        OneFormer3DHeadConfig, oneformer_3d_head
                    ).query_initializer_config.instance_embedding_head

                self.instance_embedding_head = InstanceEmbeddingHead(
                    input_channels=self.backbone_model.output_channels(),
                    class_to_id=class_to_id,
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    **asdict(embedding_head_config),
                )

            if instance_offset_head is not None:
                self.instance_offset_head = InstanceOffsetHead(
                    input_channels=self.backbone_model.output_channels(),
                    class_to_id=class_to_id,
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    **asdict(instance_offset_head),
                )

            if score_net is not None:
                if self.instance_embedding_head is None and self.instance_offset_head is None:
                    raise ValueError("ScoreNet can only be used with instance embedding and instance offset heads.")

                self.score_net = ScoreNet(
                    self.backbone_model.output_channels() + 3,
                    blocks=score_net.blocks,
                    encoder_channels=score_net.encoder_channels,
                )
                self.score_net_loss = ScoreNetLoss(
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    lower_threshold=score_net.lower_threshold,
                    upper_threshold=score_net.upper_threshold,
                )

        self._log_metrics_per_file = log_metrics_per_file
        self.semantic_segmentation_metrics = torch.nn.ModuleDict()
        self.coarse_semantic_segmentation_metrics = torch.nn.ModuleDict()
        self.instance_segmentation_metrics = MetricCollection([])

        self.has_prediction: Dict[str, Dict[str, numpy.ndarray]] = {}
        self.semantic_segmentation: Dict[str, Dict[str, numpy.ndarray]] = {}
        self.semantic_segmentation_target: Dict[str, Dict[str, numpy.ndarray]] = {}
        self.coarse_semantic_segmentation: Dict[str, Dict[str, numpy.ndarray]] = {}
        self.coarse_semantic_segmentation_target: Dict[str, Dict[str, numpy.ndarray]] = {}
        self.instance_segmentation: Dict[str, Dict[str, numpy.ndarray]] = {}
        self.instance_segmentation_target: Dict[str, Dict[str, numpy.ndarray]] = {}
        self.initialize_buffers()

    def initialize_buffers(self) -> None:
        """
        Initializes prediction buffers.
        """

        self.has_prediction = {"train": {}, "val": {}, "test": {}, "predict": {}}
        self.semantic_segmentation = {
            "train": {},
            "val": {},
            "test": {},
            "predict": {},
        }
        self.semantic_segmentation_target = {"train": {}, "val": {}, "test": {}}
        self.coarse_semantic_segmentation = {
            "train": {},
            "val": {},
            "test": {},
            "predict": {},
        }
        self.coarse_semantic_segmentation_target = {
            "train": {},
            "val": {},
            "test": {},
        }
        self.instance_segmentation = {
            "train": {},
            "val": {},
            "test": {},
            "predict": {},
        }
        self.instance_segmentation_target = {"train": {}, "val": {}, "test": {}}

    def configure_optimizers(  # type: ignore[override]
        self,
    ) -> Dict[str, Optional[Union[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, TimmScheduler]]]:
        parameters: List[torch.nn.parameter.Parameter] = []
        for name, submodule in self.named_children():
            if "metric" not in name:
                parameters.extend(submodule.parameters())
        optimizer_lr_scheduler: Dict[str, Any] = {}
        optimizer_lr_scheduler["optimizer"] = torch.optim.SGD(parameters, lr=self.hparams["learning_rate"])

        if self.hparams["learning_rate_scheduler"] == "cosine_annealing":
            optimizer_lr_scheduler["lr_scheduler"] = CosineLRScheduler(
                optimizer_lr_scheduler["optimizer"],
                t_initial=self.hparams["epochs"],
                lr_min=self.hparams["learning_rate_scheduler_min_lr"],
                cycle_limit=1,
                warmup_t=self.hparams["learning_rate_scheduler_warmup"],
                warmup_lr_init=0,
            )

        return optimizer_lr_scheduler

    def lr_scheduler_step(
        self,
        scheduler: Union[torch.optim.lr_scheduler.LRScheduler, torch.optim.lr_scheduler.ReduceLROnPlateau],
        metric: Optional[Any],
    ) -> None:

        if isinstance(scheduler, CosineLRScheduler):
            scheduler.step(epoch=self.current_epoch)
        elif isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(metric)  # type: ignore[arg-type]
        else:
            scheduler.step()

    def forward(  # pylint: disable=arguments-differ, too-many-locals, too-many-branches, too-many-statements
        self,
        x: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        center_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        r"""
        Forward pass of the model.

        Args:
            x: Model input.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            center_mask: Boolean mask indicating which points are located in the center part of the input point clouds

        Returns:
            A dictionary containing the model predictions. Depending on the task and the chosen model heads, it may
            contain the keys `"semantic_segmentation"`, `"coarse_semantic_segmentation"`, `"instance_embeddings"`,
            `"instance_offsets"`, and `"instance_segmentation"`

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
            | :math:`N = \text{ number of points }`
            | :math:`D = \text{ number of input feature channels }`
            | :math:`B = \text{ batch size}`
            | :math:`C = \text{ number of semantic classes }`
            | :math:`C' = \text{ number of coarse semantic classes }`
            | :math:`O = \text{ number of offset dimensions }`
            | :math:`E = \text{ number of embedding dimensions }`
        """

        device = x.device

        if x.dtype == torch.double:
            x = x.float()  # this precision should be sufficient for most use cases

        if center_mask is None:
            center_mask = torch.ones(len(x), device=device, dtype=torch.bool)

        # this memory caching of PyTorch does not work very well for variable-sized batches
        # so we have to manually empty the cache to avoid out-of-memory errors
        torch.cuda.empty_cache()

        # Request voxel outputs only when OneFormer head is active
        backbone_features = self.backbone_model(x, batch_indices, point_cloud_sizes)

        output = {}
        for head_name, head in [
            ("semantic_segmentation", self.semantic_seg_head),
            ("instance_embeddings", self.instance_embedding_head),
            ("instance_offsets", self.instance_offset_head),
        ]:
            if head is not None:
                output[head_name] = head(backbone_features)

        if self.coarse_semantic_seg_head is not None:
            if self.oneformer_3d_head is None:
                output["coarse_semantic_segmentation"] = self.coarse_semantic_seg_head(output["semantic_segmentation"])
            else:
                output["coarse_semantic_segmentation"] = self.coarse_semantic_seg_head(backbone_features)

        if self.oneformer_3d_head is not None:
            semantic_labels = output.get("coarse_semantic_segmentation")
            if semantic_labels is not None:
                semantic_labels = torch.argmax(semantic_labels, dim=-1)
            output["oneformer_3d"] = self.oneformer_3d_head(
                x,
                backbone_features,
                batch_indices,
                point_cloud_sizes,
                instance_embeddings=output.get(
                    "instance_embeddings",
                ),
                semantic_labels=semantic_labels,
            )
            output["semantic_segmentation"] = output["oneformer_3d"]["semantic_segmentation"]

        if not self.training or self.score_net is not None:
            instance_proposals = []
            instance_proposal_sizes = []
            for head_name, head in [
                # instance proposals from instance embedding head should not be used if the head is part of the
                # OneFormer3D head
                ("instance_embeddings", self.instance_embedding_head if self.oneformer_3d_head is None else None),
                ("instance_offsets", self.instance_offset_head),
                *([("oneformer_3d", self.oneformer_3d_head)] if not self.training else []),
            ]:
                if head is None:
                    continue
                if self.hparams["task"] == "panoptic_segmentation":
                    if self._instance_seg_config.use_coarse_segmentation_for_instance_masking:
                        semantic_segmentation_labels = output["coarse_semantic_segmentation"]
                    else:
                        semantic_segmentation_labels = output["semantic_segmentation"]
                    semantic_segmentation_labels = torch.argmax(semantic_segmentation_labels, dim=-1)
                else:
                    semantic_segmentation_labels = None

                if head_name in ["instance_embeddings", "oneformer_3d"]:
                    args = [output[head_name], batch_indices]
                else:
                    args = [x[:, :3], output[head_name], batch_indices]

                current_instance_proposals = head.get_instance_proposals(
                    *args, semantic_segmentation_labels=semantic_segmentation_labels
                )
                for instance_proposal in current_instance_proposals:
                    if center_mask[instance_proposal].any():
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
                instance_coords = x[output["instances"], :3]
                instance_features_backbone = backbone_features[output["instances"]]

                output["instance_score_logits"] = self.score_net(
                    torch.column_stack([instance_coords, instance_features_backbone]),
                    output["instance_batch_indices"],
                    output["instance_sizes"],
                )
            else:
                output["instance_score_logits"] = torch.empty((0,), device=device, dtype=torch.long)
            output["instance_scores"] = torch.nn.functional.sigmoid(output["instance_score_logits"])

        if not self.training and self.hparams.task in [  # type: ignore[attr-defined]
            "instance_segmentation",
            "panoptic_segmentation",
        ]:
            output["instance_segmentation"] = self._postprocess_instance_proposals(x, output)

        return output

    def _postprocess_instance_proposals(self, x: torch.Tensor, output: Dict[str, Any]) -> torch.Tensor:
        r"""
        Merges the instance proposals using non-maximum suppression, resolves overlaps between the remaining instances
        and maps the instance IDs to a consecutive range.

        Args:
            x: Model input.
            output: Model output.

        Returns:
            Instance IDs for each point.

        Shape:
            - :attr:`x`: :math:`(N, D)`
            - Output: :math:`(N)`

            | where
            |
            | :math:`N = \text{ number of points }`
            | :math:`D = \text{ number of input feature channels }`
        """

        if self.oneformer_3d_head is not None:
            full_instance_ids = torch.full(
                (len(x),), fill_value=self._instance_seg_config.invalid_instance_id, dtype=torch.long, device=x.device
            )
            full_instance_ids[output["instances"]] = output["instance_batch_indices"]

            return full_instance_ids

        if "instance_score_logits" not in output:
            instance_scores = numpy.ones(len(output["instance_sizes"]), dtype=numpy.float32)
        else:
            instance_scores = torch.nn.functional.sigmoid(output["instance_score_logits"]).detach().cpu().numpy()
        instances = output["instances"].cpu().numpy()
        instance_sizes = output["instance_sizes"].cpu().numpy()
        instance_batch_indices = output["instance_batch_indices"].cpu().numpy()

        # non-maximum suppression of predicted instances
        ious = compute_pairwise_ious(instances, instance_sizes)
        picked_instance_ids = non_max_suppression(
            ious, instance_scores, iou_threshold=self._instance_seg_config.threshold_non_max_suppression
        )

        picked_instance_ids = numpy.sort(picked_instance_ids)
        instance_sizes = instance_sizes[picked_instance_ids]
        instance_mask = numpy.isin(instance_batch_indices, picked_instance_ids)
        instances = instances[instance_mask]
        instance_scores = instance_scores[picked_instance_ids]  # type: ignore[assignment]

        # when using multiple instance segmentation heads, the instances detected by the different heads can still
        # overlap, after non-maximum suppression, i.e., points can be assigned to multiple instances
        # such overlaps are resolved here, prefering the instances with higher scores
        if self.instance_embedding_head is not None and self.instance_offset_head is not None:
            instances, instance_batch_indices, instance_sizes = resolve_instance_overlaps(
                instances, instance_sizes, instance_scores
            )

        instance_ids = cast(
            numpy.ndarray,
            make_labels_consecutive(
                instance_batch_indices + self._instance_seg_config.invalid_instance_id + 1,
                ignore_id=self._instance_seg_config.invalid_instance_id,
                inplace=True,
            ),
        )

        full_instance_ids_np = numpy.full(
            (len(x),), fill_value=self._instance_seg_config.invalid_instance_id, dtype=numpy.int64
        )
        full_instance_ids_np[instances] = instance_ids

        return torch.from_numpy(full_instance_ids_np).to(x.device)

    def training_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int
    ) -> torch.Tensor:
        """
        A single training step.

        Args:
            batch: A training batch.
            batch_idx: Index of the training batch.

        Returns:
            Training loss for the batch.
        """

        if self.hparams["save_input_dir"] is not None:
            self.save_inputs(batch, batch_idx)

        output = self(
            batch["points"], batch["batch_indices"], batch["point_cloud_sizes"], center_mask=batch["is_in_center"]
        )

        if self.coarse_semantic_seg_head is not None and "semantic_segmentation_target" in batch:
            batch["coarse_semantic_segmentation_target"] = self.coarse_semantic_seg_head.class_remapping[
                batch["semantic_segmentation_target"]
            ]

        loss, loss_dict = self.compute_loss(output, batch, return_individual_losses=True)
        for key, head_loss in loss_dict.items():
            self.log(f"train/loss/{key}", head_loss.detach(), on_step=True, batch_size=len(batch["point_cloud_sizes"]))

        self.log("train/loss", loss.detach(), on_step=True, batch_size=len(batch["point_cloud_sizes"]))

        return loss

    def on_train_epoch_start(self):
        """Called in the training loop at the very start of the epoch."""

        if self._base_seed is not None:
            self.trainer.train_dataloader.seed = self._base_seed + self.trainer.current_epoch

    def on_validation_start(self) -> None:
        """
        Called at the beginning of validation.
        """

        self.initialize_buffers()
        self.reset_metrics()

    def validation_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """
        A single validation step.

        Args:
            batch: A validation batch.
            batch_idx: Index of the validation batch.
            dataloader_idx: Index of the validation dataloader.

        Returns:
            Validation loss for the batch.
        """

        output = self(
            batch["points"], batch["batch_indices"], batch["point_cloud_sizes"], center_mask=batch["is_in_center"]
        )

        if self.coarse_semantic_seg_head is not None and "semantic_segmentation_target" in batch:
            batch["coarse_semantic_segmentation_target"] = self.coarse_semantic_seg_head.class_remapping[
                batch["semantic_segmentation_target"]
            ]
            batch["coarse_semantic_segmentation_target_not_selected"] = self.coarse_semantic_seg_head.class_remapping[
                batch["semantic_segmentation_target_not_selected"]
            ]

        loss, loss_dict = self.compute_loss(output, batch, return_individual_losses=True)
        for key, head_loss in loss_dict.items():
            self.log(f"val/loss/{key}", head_loss.detach(), on_step=True, batch_size=len(batch["point_cloud_sizes"]))
        self.log("val/loss", loss.detach(), on_step=True, batch_size=len(batch["point_cloud_sizes"]))

        self.interpolate_and_save_labels(batch, output, dataloader_idx, batch_idx)
        for dataset_id in numpy.unique(batch["dataset_id"]):
            self.update_metrics("train" if dataloader_idx == 0 else "val", cast(str, dataset_id))

        return loss

    def on_validation_epoch_end(self):  # pylint: disable=too-many-branches
        metrics_to_log = {}

        if self.hparams.task in ["semantic_segmentation", "panoptic_segmentation"]:
            for group_name, metric_group in self.semantic_segmentation_metrics.items():
                if not self._log_metrics_per_file and "total" not in group_name:
                    continue
                for metric_name, metric in metric_group.items():
                    metric_value = metric.compute()
                    mean_metric_value = metric_value.mean()
                    metrics_to_log[f"{group_name}/m_{metric_name}"] = mean_metric_value
                    for class_id, class_name in self._id_to_class.items():
                        class_name = class_name.replace(" ", "_").lower()
                        metrics_to_log[f"{group_name}/{metric_name}_{class_name}"] = metric_value[class_id]

            if self.coarse_semantic_seg_head is not None:
                for group_name, metric_group in self.coarse_semantic_segmentation_metrics.items():
                    if not self._log_metrics_per_file and "total" not in group_name:
                        continue
                    for metric_name, metric in metric_group.items():
                        metric_value = metric.compute()
                        mean_metric_value = metric_value.mean()
                        metrics_to_log[f"{group_name}/coarse_{metric_name}"] = mean_metric_value
                        for class_id, class_name in self.coarse_semantic_seg_head.id_to_class().items():
                            class_name = class_name.replace(" ", "_").lower()
                            metrics_to_log[f"{group_name}/coarse_{metric_name}_{class_name}"] = metric_value[class_id]

        if self.hparams.task in ["instance_segmentation", "panoptic_segmentation"]:
            for group_name, metric_collection in self.instance_segmentation_metrics.items():
                if not self._log_metrics_per_file and "total" not in group_name:
                    continue
                metrics_to_log.update(metric_collection.compute())

        self.log_dict(metrics_to_log)

    def on_test_start(self) -> None:
        """
        Called at the beginning of testing.
        """

        self.reset_metrics()

    def test_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """
        A single test step.

        Args:
            batch: A test batch.
            batch_idx: Index of the test batch.
            dataloader_idx: Index of the test dataloader.

        Returns:
            Test loss for the batch.
        """

        output = self(
            batch["points"], batch["batch_indices"], batch["point_cloud_sizes"], center_mask=batch["is_in_center"]
        )

        if self.coarse_semantic_seg_head is not None and "semantic_segmentation_target" in batch:
            batch["coarse_semantic_segmentation_target"] = self.coarse_semantic_seg_head.class_remapping[
                batch["semantic_segmentation_target"]
            ]
            batch["coarse_semantic_segmentation_target_not_selected"] = self.coarse_semantic_seg_head.class_remapping[
                batch["semantic_segmentation_target_not_selected"]
            ]

        loss, loss_dict = self.compute_loss(output, batch, return_individual_losses=True)
        for key, head_loss in loss_dict.items():
            self.log(f"test/loss/{key}", head_loss.detach(), on_step=True, batch_size=len(batch["point_cloud_sizes"]))
        self.log("test/loss", loss.detach(), on_step=True, batch_size=len(batch["point_cloud_sizes"]))

        self.interpolate_and_save_labels(batch, output, dataloader_idx, batch_idx)
        # assert len(numpy.unique(batch["dataset_id"])) == 1
        for dataset_id in numpy.unique(batch["dataset_id"]):
            self.update_metrics("test", cast(str, dataset_id))

        return loss

    def predict_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """
        A single prediction step.

        Args:
            batch: A prediction batch.
            batch_idx: Index of the prediction batch.
            dataloader_idx: Index of the prediction dataloader.

        Returns:
            Validation loss for the batch.
        """

        output = self(
            batch["points"], batch["batch_indices"], batch["point_cloud_sizes"], center_mask=batch["is_in_center"]
        )

        if self.coarse_semantic_seg_head is not None and "semantic_segmentation_target" in batch:
            batch["coarse_semantic_segmentation_target"] = self.coarse_semantic_seg_head.class_remapping[
                batch["semantic_segmentation_target"]
            ]
            batch["coarse_semantic_segmentation_target_not_selected"] = self.coarse_semantic_seg_head.class_remapping[
                batch["semantic_segmentation_target_not_selected"]
            ]

        self.interpolate_and_save_labels(batch, output, dataloader_idx, batch_idx)

        return output

    def _create_semantic_segmentation_metrics(self, num_classes: int) -> Dict[str, Metric]:
        """
        Creates semantic segmentation metrics.

        Args:
            num_classes: Number of classes.
        """

        return {
            "iou": MultiClassJaccardIndex(num_classes=num_classes, average="none"),
            "precision": MultiClassPrecision(num_classes=num_classes, average="none"),
            "recall": MultiClassRecall(num_classes=num_classes, average="none"),
        }

    def _create_instance_segmentation_metrics(self, prefix: Optional[str] = None) -> MetricCollection:
        """
        Creates instance segmentation metrics.

        Args:
            prefix: A string to append in front of the keys of the output dict created by the metric collection.
                Defaults to :code:`None`.
        """

        detection_matching_method = self._instance_seg_config.detection_metric_matching_method
        segmentation_matching_method = self._instance_seg_config.segmentation_metric_matching_method

        return MetricCollection(
            {
                "instance_detection_f1_score": InstanceDetectionF1Score(
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    matching_method=detection_matching_method,  # type: ignore[arg-type]
                ),
                "instance_detection_precision": InstanceDetectionPrecision(
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    matching_method=detection_matching_method,  # type: ignore[arg-type]
                ),
                "instance_detection_recall": InstanceDetectionRecall(
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    matching_method=detection_matching_method,  # type: ignore[arg-type]
                ),
                "instance_segmentation_m_iou": InstanceSegmentationMeanIoU(
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    matching_method=segmentation_matching_method,  # type: ignore[arg-type]
                ),
                "instance_segmentation_m_precision": InstanceSegmentationMeanPrecision(
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    matching_method=segmentation_matching_method,  # type: ignore[arg-type]
                ),
                "instance_segmentation_m_recall": InstanceSegmentationMeanRecall(
                    invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                    matching_method=segmentation_matching_method,  # type: ignore[arg-type]
                ),
            },
            prefix=prefix,
            compute_groups=[
                ["instance_detection_f1_score", "instance_detection_precision", "instance_detection_recall"],
                ["instance_segmentation_m_iou", "instance_segmentation_m_precision", "instance_segmentation_m_recall"],
            ],
        )

    def init_prediction_buffers_and_metrics(  # pylint: disable=too-many-branches
        self,
        group: Literal["train", "val", "test", "predict"],
        dataset_id: str,
        dataset_size: int,
        *,
        evaluation: bool = False,
    ) -> None:
        """
        Creates buffers for storing prediction results and the corresponding metric objects.
        """

        if dataset_id in self.has_prediction[group]:
            return

        device = self.metrics_device

        self.has_prediction[group][dataset_id] = numpy.zeros((dataset_size,), dtype=bool)

        for key, task, create_only_for_eval in [
            ("semantic_segmentation", "semantic_segmentation", False),
            ("semantic_segmentation_target", "semantic_segmentation", True),
            ("coarse_semantic_segmentation", "semantic_segmentation", False),
            ("coarse_semantic_segmentation_target", "semantic_segmentation", True),
            ("instance_segmentation", "instance_segmentation", False),
            ("instance_segmentation_target", "instance_segmentation", True),
        ]:
            if self.hparams["task"] not in ["panoptic_segmentation", task]:
                continue

            buffer = getattr(self, key)

            if (
                (create_only_for_eval and not evaluation)
                or dataset_id in buffer[group]
                or ("coarse_semantic_segmentation" in key and self.coarse_semantic_seg_head is None)
            ):
                continue

            if key in ["instance_segmentation", "instance_segmentation_target"]:
                buffer[group][dataset_id] = numpy.full(
                    (dataset_size,), fill_value=self._instance_seg_config.invalid_instance_id, dtype=numpy.int64
                )
            else:
                buffer[group][dataset_id] = numpy.full((dataset_size,), fill_value=-1, dtype=numpy.int64)

            setattr(self, key, buffer)

        if evaluation and self.hparams["task"] in ["semantic_segmentation", "panoptic_segmentation"]:
            if f"{group}/total" not in self.semantic_segmentation_metrics:
                self.semantic_segmentation_metrics[f"{group}/total"] = torch.nn.ModuleDict(
                    self._create_semantic_segmentation_metrics(self._num_classes)
                ).to(device)
            if self._log_metrics_per_file and f"{group}/{dataset_id}" not in self.semantic_segmentation_metrics:
                self.semantic_segmentation_metrics[f"{group}/{dataset_id}"] = torch.nn.ModuleDict(
                    self._create_semantic_segmentation_metrics(self._num_classes)
                ).to(device)
            if self.coarse_semantic_seg_head is not None:
                num_coarse_classes = len(self.coarse_semantic_seg_head.id_to_class())
                if f"{group}/total" not in self.coarse_semantic_segmentation_metrics:
                    self.coarse_semantic_segmentation_metrics[f"{group}/total"] = torch.nn.ModuleDict(
                        self._create_semantic_segmentation_metrics(num_coarse_classes)
                    ).to(device)
                if (
                    self._log_metrics_per_file
                    and f"{group}/{dataset_id}" not in self.coarse_semantic_segmentation_metrics
                ):
                    self.coarse_semantic_segmentation_metrics[f"{group}/{dataset_id}"] = torch.nn.ModuleDict(
                        self._create_semantic_segmentation_metrics(num_coarse_classes)
                    ).to(device)
        if evaluation and self.hparams["task"] in ["instance_segmentation", "panoptic_segmentation"]:
            if f"{group}/total" not in self.instance_segmentation_metrics:
                self.instance_segmentation_metrics[f"{group}/total"] = self._create_instance_segmentation_metrics(
                    prefix=f"{group}/total/"
                ).to(device)
            if self._log_metrics_per_file and f"{group}/{dataset_id}" not in self.instance_segmentation_metrics:
                self.instance_segmentation_metrics[f"{group}/{dataset_id}"] = (
                    self._create_instance_segmentation_metrics(prefix=f"{group}/{dataset_id}").to(device)
                )

    def compute_loss(
        self,
        output: Dict[str, torch.Tensor],
        batch: Dict[str, Union[torch.Tensor, List[str]]],
        return_individual_losses: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Computes the loss.

        Args:
            output: Output of the forward method.
            batch: Batch containing the corresponding ground-truht information.
            return_individual_losses: Whether a dictionary containing the losses of the individual model
            heads should be returned. Defaults to :code:`False`.

        Returns:
            Scalar loss value.
            Optional (return_individual_losses): A dictionary containing the losses of the individual model heads.
            Depending on the model configuration, the dictionary may contain the following keys:
            :code:`"semantic_segmentation"`, :code:`"coarse_semantic_segmentation"`, :code:`"instance_embeddings"`,
            :code:`"instance_offsets"`, and :code:`"score_net"`.
        """

        device = cast(torch.Tensor, batch["points"]).device
        loss = torch.tensor(0.0, device=device, dtype=torch.float)
        loss_dict: Dict[str, torch.Tensor] = {}
        if self.score_net is not None and len(output["instances"]) > 0:
            local_loss = self._score_net_loss_weight * self.score_net_loss(  # type: ignore[misc]
                output["instance_score_logits"],
                output.pop("instances"),
                output.pop("instance_sizes"),
                batch["instance_segmentation_target"],
            )
            loss = loss + local_loss
            loss_dict["score_net"] = local_loss

        if self.oneformer_3d_head is not None:
            local_loss = self.oneformer_3d_head.compute_loss(
                output["oneformer_3d"],
                batch["semantic_segmentation_target"],
                batch["instance_segmentation_target"],
                batch["batch_indices"],
            )
            loss += local_loss
            loss_dict["oneformer_3d"] = local_loss

        # apart from ScoreNet, only points in the center region of a tile are considered in the loss computation
        center_indices = torch.nonzero(cast(torch.Tensor, batch["is_in_center"])).view(-1)

        output = output.copy()
        for key in ["semantic_segmentation", "coarse_semantic_segmentation", "instance_embeddings", "instance_offsets"]:
            if key in output:
                output[key] = output[key][center_indices]

        batch = batch.copy()
        for key in [
            "batch_indices",
            "semantic_segmentation_target",
            "coarse_semantic_segmentation_target",
            "instance_segmentation_target",
            "instance_segmentation_offset_target",
        ]:
            if key in batch:
                batch[key] = cast(torch.Tensor, batch[key][center_indices])

        if self.semantic_seg_head is not None:
            local_loss = self.semantic_seg_head.compute_loss(
                output["semantic_segmentation"], batch["semantic_segmentation_target"]
            )
            loss = loss + local_loss
            loss_dict["semantic_segmentation"] = local_loss

        if self.coarse_semantic_seg_head is not None:
            local_loss = self.coarse_semantic_seg_head.compute_loss(
                output["coarse_semantic_segmentation"], batch["coarse_semantic_segmentation_target"]
            )
            loss = loss + local_loss
            loss_dict["coarse_semantic_segmentation"] = local_loss

        if self.instance_embedding_head is not None:
            local_loss = self.instance_embedding_head.compute_loss(
                output["instance_embeddings"], batch["instance_segmentation_target"], batch["batch_indices"]
            )
            loss += local_loss
            loss_dict["instance_embeddings"] = local_loss

        if self.instance_offset_head is not None:
            local_loss = self.instance_offset_head.compute_loss(
                output["instance_offsets"],
                batch["instance_segmentation_offset_target"],
                batch["instance_segmentation_target"],
            )
            loss = loss + local_loss
            loss_dict["instance_offsets"] = local_loss

        if return_individual_losses:
            return loss, loss_dict

        return loss

    def _current_dataloader(self, dataloader_idx: int = 0):
        stage = getattr(self.trainer.state.stage, "value")
        dataloader = None
        if stage == "train":
            dataloader = self.trainer.train_dataloader
        if stage == "validate":
            dataloader = self.trainer.val_dataloaders[dataloader_idx]  # type: ignore[index]
        elif stage == "test":
            dataloader = self.trainer.test_dataloaders
        elif stage == "predict":
            dataloader = self.trainer.predict_dataloaders
        elif stage == "sanity_check":
            dataloader = self.trainer.val_dataloaders[dataloader_idx]  # type: ignore[index]

        if dataloader is None:
            raise ValueError(f"No dataloader was found for stage {stage} and dataloader_idx {dataloader_idx}.")

        return dataloader

    def interpolate_and_save_labels(  # pylint: disable=too-many-branches, too-many-locals, too-many-statements
        self, input_batch: Dict[str, Any], output_batch: Dict[str, torch.Tensor], dataloader_idx: int, batch_idx: int
    ) -> None:
        """
        Interpolates the labels for points not selected as model input and saves the predictions in the output buffers.

        Args:
            group: Group of buffers in which to save the results.
            batch: Input batch.
            output: Corresponding output of the forward method.
        """

        task = self.hparams["task"]

        dataloader = self._current_dataloader(dataloader_idx=dataloader_idx)

        stage = getattr(self.trainer.state.stage, "value")
        group = stage
        if stage in ["validate", "sanity_check"]:
            group = "train" if dataloader_idx == 0 else "val"

        for dataset_id in numpy.unique(input_batch["dataset_id"]):
            dataset_size = dataloader.dataset_size(dataset_id)
            self.init_prediction_buffers_and_metrics(group, dataset_id, dataset_size, evaluation=group != "predict")

        indices_without_buffer = {
            "": torch.nonzero(input_batch["is_in_center"]).view(-1),
            "_not_selected": torch.nonzero(input_batch["is_in_center_not_selected"]).view(-1),
        }

        output_batch_without_buffer: Dict[str, torch.Tensor] = {}
        for key in ["semantic_segmentation", "coarse_semantic_segmentation"]:
            if key in output_batch:
                output_batch_without_buffer[key] = output_batch[key][indices_without_buffer[""]]

        input_batch_without_buffer: Dict[str, torch.Tensor] = {}
        for key in [
            "points",
            "indices",
            "semantic_segmentation_target",
            "coarse_semantic_segmentation_target",
            "instance_segmentation_target",
            "batch_indices",
        ]:
            for suffix in ["", "_not_selected"]:
                if key.endswith("target") and stage == "predict":
                    continue
                if key in input_batch:
                    input_batch_without_buffer[f"{key}{suffix}"] = input_batch[f"{key}{suffix}"][
                        indices_without_buffer[suffix]
                    ]

        for suffix in ["", "_not_selected"]:
            input_batch_without_buffer[f"point_cloud_sizes{suffix}"] = torch.bincount(
                input_batch_without_buffer[f"batch_indices{suffix}"], minlength=len(input_batch["point_cloud_sizes"])
            )

        interpolated_values_without_buffer: Dict[str, List[torch.Tensor]] = {}
        interpolated_values_with_buffer: Dict[str, List[torch.Tensor]] = {}

        # for semantic segmentation, the buffer is not used
        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            keys = ["semantic_segmentation"]
            if self.coarse_semantic_seg_head is not None:
                keys.append("coarse_semantic_segmentation")

            for key in keys:
                output_batch_without_buffer[key] = torch.argmax(
                    output_batch_without_buffer[key], dim=-1
                )  # get class IDs from predicted probabilities

            interpolated_values_without_buffer.update(
                **self.interpolate_labels(
                    output_batch_without_buffer,
                    keys,
                    input_batch_without_buffer["points"][:, :3],
                    input_batch_without_buffer["points_not_selected"][:, :3],
                    input_batch_without_buffer["batch_indices"],
                    input_batch_without_buffer["batch_indices_not_selected"],
                    input_batch_without_buffer["point_cloud_sizes"],
                    input_batch_without_buffer["point_cloud_sizes_not_selected"],
                )
            )

        if task in ["instance_segmentation", "panoptic_segmentation"]:
            interpolated_values_with_buffer.update(
                **self.interpolate_labels(
                    output_batch,
                    ["instance_segmentation"],
                    input_batch["points"][:, :3],
                    input_batch["points_not_selected"][:, :3],
                    input_batch["batch_indices"],
                    input_batch["batch_indices_not_selected"],
                    input_batch["point_cloud_sizes"],
                    input_batch["point_cloud_sizes_not_selected"],
                )
            )

        for key in [  # type: ignore[assignment]
            "indices",
            "semantic_segmentation_target" if task in ["panoptic_segmentation", "semantic_segmentation"] else None,
            "coarse_semantic_segmentation_target" if self.coarse_semantic_seg_head is not None else None,
            "instance_segmentation_target" if task in ["panoptic_segmentation", "instance_segmentation"] else None,
        ]:
            if key not in input_batch_without_buffer:
                continue
            values_split = input_batch_without_buffer[key].split(
                input_batch_without_buffer["point_cloud_sizes"].tolist()
            )
            values_not_selected_split = input_batch_without_buffer[f"{key}_not_selected"].split(
                input_batch_without_buffer["point_cloud_sizes_not_selected"].tolist()
            )
            interpolated_values_without_buffer[key] = [
                torch.concatenate([val_1, val_2]) for (val_1, val_2) in zip(values_split, values_not_selected_split)
            ]

        for key in [
            "indices",
            "is_in_center",
        ]:
            if key not in input_batch:
                continue
            values_split = input_batch[key].split(input_batch["point_cloud_sizes"].tolist())
            values_not_selected_split = input_batch[f"{key}_not_selected"].split(
                input_batch["point_cloud_sizes_not_selected"].tolist()
            )
            interpolated_values_with_buffer[key] = [
                torch.concatenate([val_1, val_2]) for (val_1, val_2) in zip(values_split, values_not_selected_split)
            ]

        for i, dataset_id in enumerate(input_batch["dataset_id"]):
            point_indices = interpolated_values_without_buffer["indices"][i].cpu().numpy()
            self.has_prediction[group][dataset_id][point_indices] = True
            for key in [
                "semantic_segmentation",
                "semantic_segmentation_target",
                "coarse_semantic_segmentation",
                "coarse_semantic_segmentation_target",
                "instance_segmentation",
                "instance_segmentation_target",
            ]:

                buffer = getattr(self, key)

                if key == "instance_segmentation":
                    if key not in interpolated_values_with_buffer:
                        continue

                    point_indices_full = interpolated_values_with_buffer["indices"][i].cpu().numpy()
                    is_in_center = interpolated_values_with_buffer["is_in_center"][i].cpu().numpy()

                    merged_instance_ids = merge_tiles(
                        buffer[group][dataset_id],
                        interpolated_values_with_buffer[key][i].detach().cpu().numpy(),
                        point_indices_full,
                        is_in_center,
                        invalid_instance_id=self._instance_seg_config.invalid_instance_id,
                        merging_criterion=self._instance_seg_config.merging_criterion,  # type: ignore[arg-type]
                        merging_threshold=self._instance_seg_config.merging_threshold,
                    )
                    buffer[group][dataset_id][point_indices] = merged_instance_ids[point_indices]
                else:
                    if key not in interpolated_values_without_buffer:
                        continue

                    buffer[group][dataset_id][point_indices] = (
                        interpolated_values_without_buffer[key][i].detach().cpu().numpy()
                    )

                setattr(self, key, buffer)

    @staticmethod
    def interpolate_labels(  # pylint: disable=too-many-positional-arguments, too-many-locals
        labels: Dict[str, torch.Tensor],
        keys: List[str],
        coords_predicted: torch.Tensor,
        coords_not_predicted: torch.Tensor,
        batch_indices_predicted: torch.Tensor,
        batch_indices_not_predicted: torch.Tensor,
        point_cloud_sizes_predicted: torch.Tensor,
        point_cloud_sizes_not_predicted: torch.Tensor,
    ) -> Dict[str, List[torch.Tensor]]:
        r"""
        Interpolates labels by assigning the label of the closest point with a label to each point without a
        label.

        Args:
            labels: Dictionary containing the label tensors to interpolated.
            keys: Keys of the items in :code:`labels` for which to interpolate the labels.
            coords_predicted: Coordinates of the points for which labels exist.
            coords_not_predicted: Coordinates of the points for which to interpolate the labels.
            batch_indices_predicted: Indices indicating to which input point cloud in the batch each point with a label
                belongs.
            batch_indices_not_predicted: Indices indicating to which input point cloud in the batch each point without a
                label belongs.
            point_cloud_sizes_predicted: Number of points with labels contained in each input point cloud.
            point_cloud_sizes_not_predicted: Number of points without labels contained in each input point cloud.

        Returns:
            Dictionary with the same keys as specified in :code:`keys` containing the interpolated labels.

        Raises:
            KeyError: If a key specified in :code:`keys` does not exist in :code:`labels`

        Shape:
            - :attr:`labels`: :math:`(N, ...)` for each dictionary item.
            - :attr:`coords_predicted`: :math:`(N, 3)`
            - :attr:`coords_not_predicted`: :math:`(N', 3)`
            - :attr:`batch_indices_predicted`: :math:`(N)`
            - :attr:`batch_indices_not_predicted`: :math:`(N')`
            - :attr:`point_cloud_sizes_predicted`: :math:`(B)`
            - :attr:`point_cloud_sizes_not_predicted`: :math:`(B)`
            - Output: :math:`(B, N_i + N_i', ...)` for each dictionary item.

            | where
            |
            | :math:`N = \text{ number of points with labels }`
            | :math:`N_i = \text{ number of points with labels in the i-th point cloud}`
            | :math:`N' = \text{ number of points without labels }`
            | :math:`N_i' = \text{ number of points without labels in the i-th point cloud}`
            | :math:`B = \text{ batch size}`
        """

        interpolate_mask = point_cloud_sizes_not_predicted > 0
        interpolate_mask_predicted = interpolate_mask[batch_indices_predicted]
        interpolate_mask_not_predicted = interpolate_mask[batch_indices_not_predicted]
        point_cloud_sizes_predicted_masked = point_cloud_sizes_predicted[interpolate_mask]
        point_cloud_sizes_not_predicted_masked = point_cloud_sizes_not_predicted[interpolate_mask]
        batch_indices_predicted_masked = torch.repeat_interleave(
            torch.arange(
                len(point_cloud_sizes_predicted_masked),
                device=point_cloud_sizes_predicted_masked.device,
                dtype=torch.long,
            ),
            point_cloud_sizes_predicted_masked,
        )
        batch_indices_not_predicted_masked = torch.repeat_interleave(
            torch.arange(
                len(point_cloud_sizes_not_predicted_masked),
                device=point_cloud_sizes_not_predicted_masked.device,
                dtype=torch.long,
            ),
            point_cloud_sizes_not_predicted_masked,
        )

        # points for which no prediction was generated receive the label of their nearest neighbor
        if len(batch_indices_not_predicted) > 0:
            neighbor_indices, _ = knn_search(
                coords_predicted[interpolate_mask_predicted],
                coords_not_predicted[interpolate_mask_not_predicted],
                batch_indices_predicted_masked,
                batch_indices_not_predicted_masked,
                point_cloud_sizes_predicted_masked,
                point_cloud_sizes_not_predicted_masked,
                k=1,
            )

        interpolated_output = {}

        for key in keys:
            if key not in labels:
                raise ValueError(f"Key {key} is not contained in the labels dictionary.")

            split_values = labels[key].split(point_cloud_sizes_predicted.tolist())

            if len(batch_indices_not_predicted) > 0:
                split_values_interpolated = labels[key][interpolate_mask_predicted][neighbor_indices.flatten()].split(
                    point_cloud_sizes_not_predicted_masked.tolist()
                )
            interpolated_values = []
            idx_2 = 0
            for idx_1, val_1 in enumerate(split_values):
                if interpolate_mask[idx_1]:
                    # pylint: disable=possibly-used-before-assignment
                    val_2 = split_values_interpolated[idx_2]
                    interpolated_values.append(torch.concatenate([val_1, val_2]))
                    idx_2 += 1
                else:
                    interpolated_values.append(val_1)
            interpolated_output[key] = interpolated_values

        return interpolated_output

    def save_inputs(self, batch: Dict[str, Any], batch_idx: int) -> None:
        """
        Saves model inputs to files.
        """

        os.makedirs(self.hparams["save_input_dir"], exist_ok=True)
        for idx in torch.unique(batch["batch_indices"]):
            point_cloud = PointCloud(
                torch.column_stack(
                    [
                        batch["points"][batch["batch_indices"] == idx],
                        batch["instance_segmentation_target"][batch["batch_indices"] == idx].unsqueeze(-1),
                        batch["semantic_segmentation_target"][batch["batch_indices"] == idx].unsqueeze(-1),
                    ]
                )
                .cpu()
                .numpy(),
                columns=[*self.hparams["backbone_model"].input_columns, "instance_id", "classification"],
            )

            point_cloud.to(os.path.join(self.hparams["save_input_dir"], f"input_{batch_idx}_{idx}.laz"))

    def reset_metrics(self):
        """Resets all evaluation metrics."""

        for metric_group in [
            *self.semantic_segmentation_metrics.values(),
            *self.coarse_semantic_segmentation_metrics.values(),
            *self.instance_segmentation_metrics.values(),
        ]:
            if isinstance(metric_group, dict):
                for metric in metric_group.values():
                    metric.reset()
            else:
                metric_group.reset()

    def update_metrics(  # pylint: disable=too-many-branches
        self, group: Literal["train", "val", "test"], dataset_id: str
    ) -> None:
        """
        Updates the evaluation metrics based on the model's predictions stored in the buffers.

        Args:
            group: Group of buffers for which to update the metrics.
            dataset_ids: IDs of the datasets for which to update the metrics.
        """

        if not self.has_prediction[group][dataset_id].all():
            return

        if self.hparams["task"] in ["semantic_segmentation", "panoptic_segmentation"]:
            for metric in self.semantic_segmentation_metrics[f"{group}/total"].values():
                metric(
                    torch.from_numpy(self.semantic_segmentation[group][dataset_id]).to(metric.device),
                    torch.from_numpy(self.semantic_segmentation_target[group][dataset_id]).to(metric.device),
                )
            if self._log_metrics_per_file:
                for metric in self.semantic_segmentation_metrics[f"{group}/{dataset_id}"].values():
                    metric(
                        torch.from_numpy(self.semantic_segmentation[group][dataset_id]).to(metric.device),
                        torch.from_numpy(self.semantic_segmentation_target[group][dataset_id]).to(metric.device),
                    )

            if self.coarse_semantic_seg_head is not None:
                for metric in self.coarse_semantic_segmentation_metrics[f"{group}/total"].values():
                    metric(
                        torch.from_numpy(self.coarse_semantic_segmentation[group][dataset_id]).to(metric.device),
                        torch.from_numpy(self.coarse_semantic_segmentation_target[group][dataset_id]).to(metric.device),
                    )
                if self._log_metrics_per_file:
                    for metric in self.coarse_semantic_segmentation_metrics[f"{group}/{dataset_id}"].values():
                        metric(
                            torch.from_numpy(self.coarse_semantic_segmentation[group][dataset_id]).to(metric.device),
                            torch.from_numpy(self.coarse_semantic_segmentation_target[group][dataset_id]).to(
                                metric.device
                            ),
                        )

        if self.hparams["task"] in ["instance_segmentation", "panoptic_segmentation"]:
            self.instance_segmentation_metrics[f"{group}/total"].update(
                torch.from_numpy(self.instance_segmentation[group][dataset_id]).to(metric.device),
                torch.from_numpy(self.instance_segmentation_target[group][dataset_id]).to(metric.device),
                reduce=True,
            )
            if self._log_metrics_per_file:
                self.instance_segmentation_metrics[f"{group}/{dataset_id}"].update(
                    torch.from_numpy(self.instance_segmentation[group][dataset_id]).to(metric.device),
                    torch.from_numpy(self.instance_segmentation_target[group][dataset_id]).to(metric.device),
                    reduce=True,
                )
