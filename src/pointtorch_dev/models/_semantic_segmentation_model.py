"""Semantic segmentation model."""

__all__ = ["SemanticSegmentationModel"]


from dataclasses import asdict
from typing import cast, Dict, List, Literal, Optional, Union, Tuple

import numpy.typing as npt
import torch

from pointtorch_dev.config import (
    CoarseSemanticSegmentationHeadConfig,
    SemanticSegmentationHeadConfig,
)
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
        coarse_semantic_seg_head: Configuration of the coarse semantic segmentation model head. Defaults to
            :code:`None`, which means that no such model head is used.
        include_buffer_in_loss: Whether points in the buffer area of a tile should be included in the loss computation.
            Defaults to :code:`True`.
        sampling_class_weight: Weighting scheme used for sampling of model inputs: :code:`"unweighted"` |
            :code:`"linear"` | :code:`"square_root"`. Defaults to :code:`square_root`.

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
        coarse_semantic_segmentation_head: Optional[CoarseSemanticSegmentationHeadConfig] = None,
        include_buffer_in_loss: bool = True,
        sampling_class_weight: Literal["unweighted", "linear", "square_root"] = "square_root",
        **kwargs,
    ):
        super().__init__(backbone_model, epochs, task, **kwargs)

        self.save_hyperparameters()

        self._id_to_class = id_to_class
        self._class_to_id = self.class_to_id(id_to_class)
        self._num_classes = len(id_to_class)
        self._class_distribution = class_distribution
        self._include_buffer_in_loss = include_buffer_in_loss

        if semantic_segmentation_head is None:
            semantic_segmentation_head = SemanticSegmentationHeadConfig()

        self.semantic_seg_head = ClassificationHead(
            input_channels=self.backbone_model.output_channels(),
            num_classes=len(self._class_to_id),
            class_distribution=class_distribution,
            sampling_class_weight=sampling_class_weight,
            **(asdict(semantic_segmentation_head)),
        )

        self.coarse_semantic_seg_head: Optional[CoarseClassificationHead] = None
        if coarse_semantic_segmentation_head is not None:
            self.coarse_semantic_seg_head = CoarseClassificationHead(
                self._num_classes,
                class_to_id=self._class_to_id,
                class_distribution=class_distribution,
                sampling_class_weight=sampling_class_weight,
                **asdict(coarse_semantic_segmentation_head),
            )

        with_coarse_semantic_segmentation = False
        coarse_id_to_class = None
        if self.coarse_semantic_seg_head is not None:
            with_coarse_semantic_segmentation = True
            coarse_id_to_class = self.coarse_semantic_seg_head.id_to_class()

        for state_config in self.semantic_segmentation_state(with_coarse_semantic_segmentation):
            self.add_state_array(**state_config)

        for metric_config in self.semantic_segmentation_metrics(id_to_class, coarse_id_to_class=coarse_id_to_class):
            self.add_metric(**metric_config)

        for output_column_config in self.semantic_segmentation_output_columns(with_coarse_semantic_segmentation):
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
            - :code:`"coarse_semantic_segmentation"`: Coarse semantic segmentation logits, if
              :code:`coarse_semantic_segmentation_head` is not :code:`None`.
            - :code:`"coarse_semantic_segmentation_target"`: Coarse semantic segmentation ground-truth labels
              computed from the semantic segmentation labels, if :code:`coarse_semantic_segmentation_head` is not
              :code:`None` and labels are provided in :code:`batch`.

        Shape:
            - :attr:`points`: :math:`(N, D)`
            - :attr:`batch_indices`: :math:`(N)`
            - :attr:`point_cloud_sizes`: :math:`(B)`
            - :attr:`center_mask`: :math:`(N)`
            - Output:
                - :code:`semantic_segmentation`: :math:`(N, C)`
                - :code:`coarse_semantic_segmentation`: :math:`(N, C')`
                - :code:`coarse_semantic_segmentation_target`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
            | :math:`D` = number of input feature channels
            | :math:`B` = batch size
            | :math:`C` = number of semantic classes
            | :math:`C'` = number of coarse semantic classes
        """

        backbone_features = self.backbone_model(points, batch_indices, point_cloud_sizes)

        output = {"semantic_segmentation": self.semantic_seg_head(backbone_features)}

        if self.coarse_semantic_seg_head is not None:
            output["coarse_semantic_segmentation"] = self.coarse_semantic_seg_head(output["semantic_segmentation"])

            if "semantic_segmentation_target" in batch:
                output["coarse_semantic_segmentation_target"] = self.coarse_semantic_seg_head.class_remapping[
                    cast(torch.Tensor, batch["semantic_segmentation_target"])
                ]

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
            - :code:`loss_dict`: A dictionary containing the losses of the individual model heads with the keys
              :code:`"semantic_segmentation"` and, optionally, :code:`"coarse_semantic_segmentation"`.
        """

        device = cast(torch.Tensor, batch["points"]).device
        loss = torch.tensor(0.0, device=device, dtype=torch.float)
        loss_dict: Dict[str, torch.Tensor] = {}

        if not self._include_buffer_in_loss and "is_in_buffer" in batch:
            center_indices = torch.nonzero(
                cast(torch.Tensor, torch.logical_not(cast(torch.Tensor, batch["is_in_buffer"])))
            ).view(-1)

            batch = batch.copy()
            for key in [
                "semantic_segmentation",
                "semantic_segmentation_target",
                "coarse_semantic_segmentation",
                "coarse_semantic_segmentation_target",
            ]:
                if key in batch:
                    batch[key] = cast(torch.Tensor, batch[key][center_indices])

        local_loss = self.semantic_seg_head.compute_loss(
            cast(torch.Tensor, batch["semantic_segmentation"]),
            cast(torch.Tensor, batch["semantic_segmentation_target"]),
        )
        loss = loss + local_loss
        loss_dict["semantic_segmentation"] = local_loss

        if self.coarse_semantic_seg_head is not None:
            local_loss = self.coarse_semantic_seg_head.compute_loss(
                cast(torch.Tensor, batch["coarse_semantic_segmentation"]),
                cast(torch.Tensor, batch["coarse_semantic_segmentation_target"]),
            )
            loss = loss + local_loss
            loss_dict["coarse_semantic_segmentation"] = local_loss

        return loss, loss_dict

    def postprocess_predictions(
        self, batch: Dict[str, Union[List[str], torch.Tensor]], batch_idx: int, dataloader_idx: int = 0
    ) -> Dict[str, Union[List[str], torch.Tensor]]:
        """
        A hook that is called during validation, testing, and prediction steps after calling the :code:`forward` and
        :code:`compute_loss`.

        Applies argmax to the segmentation logits and computes the coarse semantic segmentation ground-truth labels for
        points not selected as model input from the semantic segmentation labels.

        Args:
            batch: A dictionary containing the ground-truth information and the outputs of the forward method for the
                current batch (modified in place).
            batch_idx: Index of the input batch within the dataset.
            dataloader_idx: Index of the dataloader. During validation or sanity checking, index 0 is expected to
                correspond to the training set and index 1 to the validation set if :code:`compute_train_metrics` is
                :code:`True`. Otherwise, it is expected that there is only one dataloader.

        Returns:
            Updated batch dictionary with key :code:`"semantic_segmentation"` updated and
            :code:`coarse_semantic_segmentation_target_not_selected` added (optional).
        """

        batch["semantic_segmentation"] = torch.argmax(cast(torch.Tensor, batch["semantic_segmentation"]), dim=-1).to(
            torch.long
        )

        if self.coarse_semantic_seg_head is not None:
            batch["coarse_semantic_segmentation"] = torch.argmax(
                cast(torch.Tensor, batch["coarse_semantic_segmentation"]), dim=-1
            ).to(torch.long)
            if "semantic_segmentation_target_not_selected" in batch:
                batch["coarse_semantic_segmentation_target_not_selected"] = (
                    self.coarse_semantic_seg_head.class_remapping[
                        cast(torch.Tensor, batch["semantic_segmentation_target_not_selected"])
                    ]
                )

        return batch
