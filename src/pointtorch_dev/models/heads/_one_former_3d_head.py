"""Oneformer3D segmentation head that predicts instance and semantic masks."""  # pylint: disable=too-many-lines

__all__ = ["OneFormer3DHead"]

from dataclasses import asdict
from typing import Any, cast, Dict, List, Literal, Optional, Tuple, Union

import numpy.typing as npt
from pointtorch.operations.torch import (
    majority_voting,
    random_sampling,
    voxel_downsampling,
)
import torch
import torch.nn.functional as F
from torch import nn

from pointtorch_dev.config import (
    OneFormer3DMatcherConfig,
    OneFormer3DQueryDecoderConfig,
    OneFormer3DQueryInitializerConfig,
)
from pointtorch_dev.losses.semantic_segmentation import (
    BinaryCrossEntropyLoss,
    BinaryDiceLoss,
    CrossEntropyLoss,
    FocalLoss,
    JaccardLoss,
    SemanticSegmentationLoss,
    loss_class_weights,
)
from pointtorch_dev.models.blocks.one_former_3d import OneFormer3DQueryDecoder
from pointtorch_dev.models.blocks.one_former_3d.matchers import (
    HungarianMatcher,
    One2ManyMatcher,
    SparseMatcher,
)
from pointtorch_dev.models.blocks.one_former_3d.query_initializers import (
    ForestFormer3DQueryInitializer,
    LearnedQueriesInitializer,
    TreeisoNetQueryInitializer,
    TreeXQueryInitializer,
    VoxelSamplingQueryInitializer,
    CrownTopQueryInitializer,
)
from pointtorch_dev.operations.torch._mask_matrix_nms import mask_matrix_nms
from pointtorch_dev.transforms import RemapClasses


class OneFormer3DHead(nn.Module):  # pylint: disable=too-many-instance-attributes
    r"""
    OneFormer3D segmentation head that predicts instance and semantic masks. The head implements the architecture
    described in `Maxim Kolodiazhnyi, Anna Vorontsova, Anton Konushin, and Danila Rukhovich "Oneformer3d: One \
    Transformer for Unified Point Cloud Segmentation." Proceedings of the IEEE/CVF Conference on Computer Vision and \
    Pattern Recognition. 2024. <https://doi.org/10.1109/CVPR52733.2024.01979>`__.
    The original implementation can be found at `<https://github.com/filaPro/oneformer3d>`__.

    Args:
        input_channels: Number of input feature channels.
        class_to_id: Mapping from detailed class names to numeric class IDs.
        voxel_size: Voxel size for downsampling the input points.
        decoder_config: Configuration for the OneFormer3D query decoder.
        query_initializers: List of configurations for the initialization of the queries. Individual initializers may
            reuse the :code:`query_projection` module of another initializer via :code:`use_query_projection_from`.
        matcher_config: Configuration for the matching of predicted and ground-truth instances in the loss computation.
        max_instances: Maximum number of instances to predict.
        min_points_per_instance: Minimum number of points for the instance predictions to output.
        min_instance_score: Minimum confidence score for the instance predictions to output. Defaults to 0.75.
        instance_mask_score_normalization_threshold: Threshold for computing the quality of predicted instance masks.
            The mask quality is computed by dividing the sum of all mask probability values that are above this
            threshold by the total sum of all mask probability values. The mask quality is then multiplied with the
            instance confidence scores. If set to :code:`None` or a non-positive value, no mask quality normalization is
            applied. Defaults to 0.01.
        point_score_threshold: Minimum confidence score for including a point/voxel in an instance mask. Defaults to
            0.15.
        non_maximum_supression: Whether non-maximum suppression should be applied to the predicted instance masks.
            Defaults to :code:`True`.
        matrix_nms_kernel: Kernel to be used for matrix-based non-maximum suppression: :code:`"linear"` |
            :code:`"gaussian"`. Defaults to :code:`"linear"`.
        semantic_loss_weight: Weight of the semantic loss. Defaults to 1.0.
        instance_bce_loss_weight: Weight of the binary cross entropy loss for the instance masks. Defaults to 1.0.
        instance_dice_loss_weight: Weight of the Dice loss for the instance masks. Defaults to 1.0.
        instance_score_loss_weight: Weight of the instance score loss.
        rematch_auxiliary_layers: Whether the matching of predicted and ground-truth instances should be recomputed for
            auxiliary decoder layers. Defaults to :code:`False`, which means that the matching from the last decoder
            layer is used for auxiliary layers.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        class_distribution: Array containing the number of points for each semantic class. The class distribution should
            correspond to the distribution of the model inputs and if the sampling of the model inputs involves any
            over- or undersampling the class distribution should reflect this. Defaults to :code:`None`. Must not be
            :code:`None`, when :code:`semantic_loss_class_weight` is set to a value other than :code:`unweighted`.
        coarse_class_to_id: Mapping that, for each semantic segmentation head that is used in the query initialization,
            contains a mapping of semantic class names to numeric class IDs.  Must be provided if the query initializer
            type (:code:`query_initializers` constructor argument) is set to :code:`"treeiso_net"`.
        semantic_loss: Type of semantic loss to be used: :code:`"cross_entropy"` | :code:`"focal"` | :code:`"jaccard"`.
        semantic_loss_exponent: Power term if the Jaccard loss is used or :math:`\gamma` term if the Focal loss is used.
            Ignored if the cross-entropy loss is used.
        semantic_loss_class_weight: Weighting scheme for computing the weight of each class in the loss based on its
            frequency: :code:`"unweighted"` | :code:`"square_root"` | :code:`"linear"`. Defaults to :code:`"linear"`.
        semantic_label_smoothing: Amount of label smoothing to apply in the semantic loss computation. Defaults to 0.
        score_loss_iou_threshold: Minimum IoU score predicted instance must have with its matched target instance to be
            included in the computation of the score loss. Defaults to 0.5.
        compute_loss_on_point_level: Whether the loss should be computed on point level instead of voxel level. Defaults
            to :code:`False`.
        use_voxel_coordinates: Whether to include voxel (x,y,z) coordinates in the decoder input features. When
            enabled, voxel coordinates are concatenated to the backbone features before being passed to the decoder.
            Defaults to :code:`False`.
        allow_partial_labels: If the dataset contains heterogenous labels, this parameter defines how datasets are
            handled for which only some classes are compatible with the set of classes used by this head. If set to
            :code:`True`, only incompatible classes are masked. If set to :code:`False`, the labels for a given point
            cloud are completely masked if the labeling type includes any incompatible class. Defaults to :code:`True`.
        class_aggregation_per_labeling_type: If the dataset contains heterogenous labels, where point clouds are labeled
            with different granularities, this dictionary must be provided. It maps the ID of each labeling type to the
            corresponding class aggregation. Each class aggregation is represented as a dictionary that maps the names
            of the aggregated classes to lists of the original, detailed class names. Defaults to :code:`None`.
        class_to_id_per_labeling_type: If the dataset contains heterogenous labels, where point clouds are labeled with
            different granularities, this dictionary must be specified. It maps the ID of each labeling type to the
            corresponding mapping from class names to numeric class IDs. Defaults to :code:`None`.
        class_distribution_per_labeling_type: If the dataset contains heterogeneous labels, this dictionary may be
            specified to provide the expected number of points for each class in each labeling type. If given, these
            distributions are remapped to the full target label space before computing loss weights.
        unlabeled_class_id: A target value that is ignored in the semantic segmentation loss and metric computation.
            Must be provided if heterogeneous labels are used. Defaults to :code:`None`.
        unlabeled_instance_id: A target value that is ignored in the instance segmentation loss and metric computation.
            Defaults to :code:`None`.

    Raises:
        ValueError: If no query initializers are specified.
        ValueError: If an unknown query initializer is specified.
        ValueError: If an unknown query matcher is specified.
        ValueError: If a learned query initializer is used together with a matcher other than Hungarian matching.
        ValueError: If :code:`coarse_class_to_id` is :code:`None` and the specified query initializer type requires
            coarse semantic class mappings.
        ValueError: If a query initializer specifies target classes but no semantic masking head.
        KeyError: If invalid semantic masking heads are specified in the query initializer configs.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, too-many-branches, too-many-statements
        self,
        input_channels: int,
        class_to_id: Dict[str, int],
        voxel_size: float,
        decoder_config: OneFormer3DQueryDecoderConfig,
        query_initializers: List[OneFormer3DQueryInitializerConfig],
        matcher_config: OneFormer3DMatcherConfig,
        max_instances: int,
        min_points_per_instance: int,
        *,
        min_instance_score: float = 0.4,
        instance_mask_score_normalization_threshold: Optional[float] = 0.01,
        point_score_threshold: float = 0.15,
        non_maximum_supression: bool = True,
        matrix_nms_kernel: Literal["linear", "gaussian"] = "linear",
        semantic_loss_weight: float = 1.0,
        instance_bce_loss_weight: float = 1.0,
        instance_dice_loss_weight: float = 1.0,
        instance_score_loss_weight: float = 0.5,
        rematch_auxiliary_layers: bool = False,
        invalid_instance_id: int = -1,
        class_distribution: Optional[npt.NDArray] = None,
        coarse_class_to_id: Optional[Dict[str, Dict[str, int]]] = None,
        semantic_loss: Literal["cross_entropy", "focal", "jaccard"] = "cross_entropy",
        semantic_loss_exponent: float = 1.0,
        semantic_loss_class_weight: Literal["unweighted", "square_root", "linear"] = "linear",
        semantic_label_smoothing: float = 0.0,
        score_loss_iou_threshold: float = 0.5,
        compute_loss_on_point_level: bool = False,
        use_voxel_coordinates: bool = False,
        allow_partial_labels: bool = True,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        class_distribution_per_labeling_type: Optional[Dict[str, npt.NDArray]] = None,
        unlabeled_class_id: Optional[int] = None,
        unlabeled_instance_id: Optional[int] = None,
    ):
        super().__init__()

        self.voxel_size = voxel_size
        self.max_instances = max_instances
        self.min_instance_score = min_instance_score
        self.min_points_per_instance = min_points_per_instance
        self.instance_mask_score_normalization_threshold = instance_mask_score_normalization_threshold
        self.point_score_threshold = point_score_threshold
        self.non_maximum_supression = non_maximum_supression
        self.matrix_nms_kernel = matrix_nms_kernel
        self.num_classes = len(class_to_id)
        self.score_loss_iou_threshold = score_loss_iou_threshold
        self.compute_loss_on_point_level = compute_loss_on_point_level

        if (class_aggregation_per_labeling_type is None) != (class_to_id_per_labeling_type is None):
            raise ValueError(
                "class_aggregation_per_labeling_type and class_to_id_per_labeling_type must be specified together."
            )

        if unlabeled_class_id is None and (
            class_aggregation_per_labeling_type is not None or class_to_id_per_labeling_type is not None
        ):
            raise ValueError("An unlabeled class ID must be specified when using heterogenous labels.")

        self._allow_partial_labels = allow_partial_labels

        self._remap_classes_transform: Optional[RemapClasses] = None
        if class_aggregation_per_labeling_type is not None:
            self._remap_classes_transform = RemapClasses(
                class_to_id,
                classes_to_aggregate=None,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=unlabeled_class_id if unlabeled_class_id is not None else -1,
            )

        if isinstance(decoder_config, OneFormer3DQueryDecoderConfig):
            decoder_config_dict = asdict(decoder_config)
        else:
            decoder_config_dict = dict(decoder_config)

        if isinstance(matcher_config, OneFormer3DMatcherConfig):
            matcher_config_dict = asdict(matcher_config)
        else:
            matcher_config_dict = dict(matcher_config)

        self._use_voxel_coordinates = use_voxel_coordinates
        decoder_input_channels = input_channels + (3 if self._use_voxel_coordinates else 0)
        self.decoder = OneFormer3DQueryDecoder(input_channels=decoder_input_channels, **decoder_config_dict)

        self.matcher_type = matcher_config_dict.pop("type")

        self.query_initializer_types: List[str] = []
        self.query_initializer_semantic_masking: List[Optional[str]] = []
        self.query_initializers = nn.ModuleList()

        if len(query_initializers) == 0:
            raise ValueError("At least one query initializer must be configured.")

        # ForestFormer3D should always be the last query initializer since it may use the queries of other query
        # initializers as input
        query_initializers = sorted(
            query_initializers,
            key=lambda initializer_config: initializer_config.type == "forest_former_3d",
        )
        self.query_initializer_types = [query_initializer.type for query_initializer in query_initializers]

        query_initializers_dict: Dict[str, nn.Module] = {}
        query_initializer_counts_per_type: Dict[str, int] = {}

        for initializer_config in query_initializers:
            query_initializer_config_dict = asdict(initializer_config)
            query_initializer_type = query_initializer_config_dict.pop("type")
            semantic_masking_head = query_initializer_config_dict.pop("semantic_masking_head", None)
            self.query_initializer_semantic_masking.append(semantic_masking_head)
            query_initializer_config_dict.pop("use_query_projection_from")

            selected_coarse_class_to_id = None
            if query_initializer_config_dict.get("target_classes") is not None and semantic_masking_head is None:
                raise ValueError("semantic_masking_head must be specified when target_classes are set.")
            if coarse_class_to_id is not None and semantic_masking_head is not None:
                if semantic_masking_head not in coarse_class_to_id:
                    raise KeyError(f"Unknown semantic masking head: {semantic_masking_head}.")
                selected_coarse_class_to_id = coarse_class_to_id[semantic_masking_head]
            elif query_initializer_type == "treeiso_net":
                raise ValueError("coarse_class_to_id must be specified for TreeisoNet query initializer.")

            query_initializer: Any
            if query_initializer_type == "learned_queries":
                query_initializer = LearnedQueriesInitializer(
                    embedding_dim=decoder_config_dict["embedding_dim"],
                    num_classes=self.num_classes,
                    **query_initializer_config_dict,
                )
            elif query_initializer_type == "voxel_sampling":
                query_initializer = VoxelSamplingQueryInitializer(
                    input_channels=input_channels,
                    embedding_dim=decoder_config_dict["embedding_dim"],
                    num_classes=self.num_classes,
                    **query_initializer_config_dict,
                )
            elif query_initializer_type == "forest_former_3d":
                query_initializer = ForestFormer3DQueryInitializer(
                    input_channels=input_channels,
                    embedding_dim=decoder_config_dict["embedding_dim"],
                    num_classes=self.num_classes,
                    class_to_id=selected_coarse_class_to_id,
                    **query_initializer_config_dict,
                )
            elif query_initializer_type == "crown_top":
                query_initializer = CrownTopQueryInitializer(
                    input_channels=input_channels,
                    embedding_dim=decoder_config_dict["embedding_dim"],
                    num_classes=self.num_classes,
                    class_to_id=selected_coarse_class_to_id,
                    **query_initializer_config_dict,
                )
            elif query_initializer_type == "treeiso_net":
                query_initializer = TreeisoNetQueryInitializer(
                    input_channels=input_channels,
                    embedding_dim=decoder_config_dict["embedding_dim"],
                    num_classes=self.num_classes,
                    class_to_id=cast(Dict[str, int], selected_coarse_class_to_id),
                    **query_initializer_config_dict,
                )
            elif query_initializer_type == "tree_x":
                query_initializer = TreeXQueryInitializer(
                    input_channels=input_channels,
                    embedding_dim=decoder_config_dict["embedding_dim"],
                    num_classes=self.num_classes,
                    class_to_id=selected_coarse_class_to_id,
                    **query_initializer_config_dict,
                )
            else:
                raise ValueError(f"Unknown query initializer type: {query_initializer_type}.")

            query_initializer_counts_per_type[query_initializer_type] = (
                query_initializer_counts_per_type.get(query_initializer_type, 0) + 1
            )

            query_initializers_dict[
                f"{query_initializer_type}_{query_initializer_counts_per_type[query_initializer_type] - 1}"
            ] = query_initializer
            self.query_initializers.append(query_initializer)

        for initializer_config, query_initializer in zip(query_initializers, query_initializers_dict.values()):
            query_initializer_config_dict = asdict(initializer_config)
            query_initializer_type = query_initializer_config_dict.pop("type")
            use_query_projection_from = query_initializer_config_dict.get("use_query_projection_from", None)

            if use_query_projection_from is None:
                continue

            if not hasattr(query_initializer, "query_projection"):
                raise ValueError(
                    f"Query initializer '{query_initializer_type}' does not support query projection sharing."
                )

            referenced_query_initializer = None
            if use_query_projection_from in [
                "learned_queries",
                "voxel_sampling",
                "forest_former_3d",
                "crown_top",
                "treeiso_net",
                "tree_x",
            ]:
                referenced_query_initializer = query_initializers_dict.get(f"{use_query_projection_from}_0")
            elif use_query_projection_from is not None:
                referenced_query_initializer = query_initializers_dict.get(use_query_projection_from)
            if referenced_query_initializer is None:
                raise KeyError(
                    f"Unknown query initializer specified for projection initialization: {use_query_projection_from}."
                )

            if not hasattr(referenced_query_initializer, "query_projection"):
                raise ValueError(
                    f"Referenced query initializer '{use_query_projection_from}' does not provide a query projection."
                )

            query_initializer.query_projection = referenced_query_initializer.query_projection

        if "learned_queries" in self.query_initializer_types and self.matcher_type != "hungarian":
            raise ValueError("Learned query initializer requires Hungarian matcher.")

        self.matcher: Union[HungarianMatcher, SparseMatcher, One2ManyMatcher]
        if self.matcher_type == "hungarian":
            self.matcher = HungarianMatcher(**matcher_config_dict)
        elif self.matcher_type == "sparse":
            self.matcher = SparseMatcher(**matcher_config_dict)
        elif self.matcher_type == "one2many":
            self.matcher = One2ManyMatcher()
        else:
            raise ValueError(f"Unsupported query matcher type: {self.matcher_type}.")

        self._semantic_loss_weight = semantic_loss_weight

        semantic_loss_class_weights = None
        if semantic_loss_class_weight != "unweighted":
            if class_distribution is None and class_distribution_per_labeling_type is None:
                raise ValueError(
                    f"Class distribution must be specified for {semantic_loss_class_weight} class weighting."
                )
            if class_distribution is not None and len(class_distribution) != len(class_to_id):
                raise ValueError("Length of class distribution must be equal to the number of classes.")

            if class_distribution_per_labeling_type is not None:
                if self._remap_classes_transform is None:
                    raise ValueError(
                        "Class aggregation and class to ID mappings must be specified when providing class "
                        + "distributions per labeling type."
                    )
                class_distribution = self._remap_classes_transform.aggregate_class_distributions(
                    class_distribution_per_labeling_type, allow_partial_labels=allow_partial_labels
                )

            # we set the sampling weight to unweighted because the input class distribution should already correspond
            # to the adjusted class distributions after input sampling
            semantic_loss_class_weights = loss_class_weights(
                semantic_loss_class_weight, cast(npt.NDArray, class_distribution), sampling_weight="unweighted"
            )

        self._semantic_loss: SemanticSegmentationLoss
        if semantic_loss == "focal":
            self._semantic_loss = FocalLoss(
                gamma=semantic_loss_exponent,
                ignore_index=unlabeled_class_id,
                label_smoothing=semantic_label_smoothing,
                weight=semantic_loss_class_weights,
            )
        elif semantic_loss == "jaccard":
            self._semantic_loss = JaccardLoss(
                ignore_index=unlabeled_class_id,
                label_smoothing=semantic_label_smoothing,
                power=semantic_loss_exponent,
                weight=semantic_loss_class_weights,
            )
        else:
            self._semantic_loss = CrossEntropyLoss(
                ignore_index=unlabeled_class_id,
                label_smoothing=semantic_label_smoothing,
                weight=semantic_loss_class_weights,
            )

        self._instance_bce_loss_weight = instance_bce_loss_weight
        self._instance_dice_loss_weight = instance_dice_loss_weight
        self._instance_score_loss_weight = instance_score_loss_weight
        self._instance_bce_loss = BinaryCrossEntropyLoss(ignore_index=unlabeled_instance_id)
        self._instance_dice_loss = BinaryDiceLoss(ignore_index=unlabeled_instance_id)

        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._rematch_auxiliary_layers = rematch_auxiliary_layers

    def _merge_queries(
        self,
        queries_list: List[List[torch.Tensor]],
        voxel_query_indices_list: List[Optional[List[torch.Tensor]]],
        batch_size: int,
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]]]:
        r"""
        Merges the outputs of multiple query initializers into a unified query set.

        Each query initializer produces, for each batch item, a tensor whose last ``num_classes`` rows are
        semantic query embeddings and the preceding rows are instance query embeddings. This method concatenates the
        instance query embeddings from all initializers, while keeping semantic queries once.

        Args:
            queries_list: Queries for each query initializer and each batch item.
            voxel_query_indices_list: Indices of the points/voxels that were selected as instance queries by each query
                initializer for each batch item. For query initializers that do not select specific points or voxels,
                :code:`None` can be passed instead of a tensor.
            batch_size: Number of batch elements.

        Returns:
            merged_queries: List of merged queries for each batch item.
            merged_voxel_query_indices: Indices of the points/voxels that were selected as instance queries for each
                batch item. If any initializer is used that produces no voxel query indices, :code:`None` is returned
                instead.

        Shape:
            - :code:`queries_list`: :math:`(I, B, Q_i + C, E)`
            - :code:`voxel_query_indices_list`: :math:`(I, B, Q_i)` or :code:`None`
            - :code:`merged_queries`: :math:`(B, \sum_{i=1}^{I} Q_i + C, E)`
            - :code:`merged_voxel_query_indices`: :math:`(B, \sum_{i=1}^{I'} Q_i)` or :code:`None`

            | where
            |
            | :math:`I` = number of query initializers
            | :math:`I'` = number of query initializers that return voxel query indices
            | :math:`B` = batch size
            | :math:`Q_i` = number of instance queries generated by the i-th initializer
            | :math:`C` = number of semantic classes
            | :math:`E` = embedding dimension
        """
        queries: List[torch.Tensor] = []
        voxel_query_indices: Optional[List[torch.Tensor]]
        if any(indices is None for indices in voxel_query_indices_list):
            voxel_query_indices = None
        else:
            voxel_query_indices = []

        for batch_idx in range(batch_size):
            instance_queries = []
            semantic_queries = None

            for initializer_queries in queries_list:
                instance_queries.append(initializer_queries[batch_idx][: -self.num_classes])

                if semantic_queries is None:
                    semantic_queries = initializer_queries[batch_idx][-self.num_classes :]

            queries.append(torch.cat((*instance_queries, cast(torch.Tensor, semantic_queries)), dim=0))

            if voxel_query_indices is not None:
                batch_voxel_query_indices = [
                    initializer_indices[batch_idx]
                    for initializer_indices in voxel_query_indices_list
                    if initializer_indices is not None
                ]
                voxel_query_indices.append(torch.cat(batch_voxel_query_indices))

        return queries, voxel_query_indices

    def _predict_instances(  # pylint: disable=too-many-locals
        self,
        mask_logits: torch.Tensor,
        scores: torch.Tensor,
        voxel_to_point: torch.Tensor,
        return_mask_probabilities: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        r"""
        Predict instance masks and scores.

        Args:
            mask_logits: Raw mask logits for each query at the voxel level.
            scores: Confidence scores for each query.
            voxel_to_point: Indices indicating to which voxel each point belongs.
            return_mask_probabilities: Whether probabilistic instance masks should be returned.

        Returns: A tuple of with the following elements:
            instance_masks: Point-wise binary masks for each detected instance.
            instance_scores: Confidence score for each instance.
            instance_mask_probabilities: Probabilitic instance masks. Each mask element is a probability value in
                [0, 1].
            selected_query_indices: Indices of the instance queries that produced the returned instance masks

        Shape:
            - :code:`mask_logits`: :math:`(Q, V)`
            - :code:`scores`: :math:`(Q, 1)`
            - :code:`voxel_to_point`: :math:`(N)`
            - Output tuple:
                - :code:`instance_masks`: :math:`(I, N)`
                - :code:`instance_scores`: :math:`(I,)`
                - :code:`selected_query_indices`: :math:`(I)`
                - :code:`instance_mask_probabilities`: :math:`(I, N)`. If :code:`return_mask_probabilities` is
                  :code:`False`, :code:`None` is returned instead.
            |
            | where
            |
            | :math:`Q` = number of instance queries
            | :math:`V` = number of voxels
            | :math:`N` = number of points
            | :math:`I` = number of detected instances

        Raises:
            ValueError: If the length of :code:`scores` does not match the length of :code:`mask_logits`.
        """

        if len(scores) != len(mask_logits):
            raise ValueError("Length of scores must match the length of mask logits.")

        scores = scores.squeeze(-1)
        k = min(self.max_instances, len(scores))
        topk_scores, topk_query_indices = scores.topk(k, sorted=False)
        topk_mask_logits = mask_logits[topk_query_indices]
        topk_scores = self._normalize_instance_scores(topk_scores, topk_mask_logits)
        topk_mask_probs = topk_mask_logits.sigmoid()
        selected_query_indices = topk_query_indices

        if self.non_maximum_supression:
            topk_scores, topk_mask_probs, selected_indices = mask_matrix_nms(
                topk_mask_probs, topk_scores, filter_threshold=self.min_instance_score, kernel=self.matrix_nms_kernel
            )
            selected_query_indices = selected_query_indices[selected_indices]

        # Binarize voxel-level masks, then map voxel -> point
        topk_masks_voxel = topk_mask_probs > self.point_score_threshold
        topk_masks = topk_masks_voxel[:, voxel_to_point]

        # Filter by per-instance confidence threshold
        keep_by_score = topk_scores >= self.min_instance_score
        topk_scores = topk_scores[keep_by_score]
        topk_masks = topk_masks[keep_by_score]
        selected_query_indices = selected_query_indices[keep_by_score]

        # Filter very small instances by minimum point count
        num_points_per_instance = topk_masks.sum(1)
        keep_by_size = num_points_per_instance >= self.min_points_per_instance
        topk_scores = topk_scores[keep_by_size]
        topk_masks = topk_masks[keep_by_size]
        selected_query_indices = selected_query_indices[keep_by_size]

        topk_mask_probabilities = None
        if return_mask_probabilities:
            topk_mask_probabilities = topk_mask_probs[keep_by_score][keep_by_size][:, voxel_to_point]

        return topk_masks, topk_scores, selected_query_indices, topk_mask_probabilities

    def _normalize_instance_scores(self, scores: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
        """
        Optionally normalizes instance query scores by mask quality.

        Args:
            scores: Raw instance query scores.
            mask_logits: Corresponding mask logits.

        Returns:
            Possibly normalized scores with the same shape as the input scores.

        Shape:
            - :code:`scores`: :math:`(Q)`
            - :code:`mask_logits`: :math:`(Q, N)`
            - Output: :math:`(Q)`

            | where
            |
            | :math:`Q` = number of instance queries
            | :math:`N` = number of points
        """

        if (
            self.instance_mask_score_normalization_threshold is None
            or self.instance_mask_score_normalization_threshold <= 0
        ):
            return scores

        mask_probabilities = mask_logits.sigmoid()
        binary_mask_for_norm = mask_probabilities > self.instance_mask_score_normalization_threshold
        mask_quality = (mask_probabilities * binary_mask_for_norm).sum(1) / (binary_mask_for_norm.sum(1) + 1e-6)
        return scores * mask_quality

    def _predict_semantic(self, semantic_mask_logits: torch.Tensor, voxel_to_point: torch.Tensor) -> torch.Tensor:
        r"""
        Predict semantic class logits for each point by mapping from voxel to point space.

        Args:
            semantic_mask_logits: Semantic class logits at the voxel level.
            voxel_to_point: Indices indicating to which voxel each point belongs.

        Returns:
            Per-point semantic class logits.

        Shape:
            - :code:`semantic_mask_logits`: :math:`(C, V)`
            - :code:`voxel_to_point`: :math:`(N)`
            - Output: :math:`(N, C)`

            | where
            |
            | :math:`C` = number of classes
            | :math:`V` = number of voxels
            | :math:`N` = number of points
        """

        return semantic_mask_logits[:, voxel_to_point].T

    def forward(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        input_points: torch.Tensor,
        backbone_features: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        *,
        instance_embeddings: Optional[torch.Tensor] = None,
        semantic_labels: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[
        str,
        Union[
            Optional[torch.Tensor],
            List[torch.Tensor],
            Dict[str, Union[List[torch.Tensor], List[Dict[str, List[torch.Tensor]]]]],
            List[Dict[str, int]],
        ],
    ]:
        r"""
        Forward pass of the OneFormer3D head.

        Args:
            input_points: Features of the model input points without previous processing by a backbone model. The first
                three feature channels are expected to represent the xyz-coordinates of the points.
            backbone_features: Embedding features for each input point created by the backbone model.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            instance_embeddings: Per-point embedding vectors that encode instance information and are used in the
                ForestFormer3D query initialization. Defaults to :code:`None`. Must be provided if any query initializer
                in :code:`query_initializers` is set to :code:`"forest_former_3d"`.
            semantic_labels: Mapping containing the semantic labels to be used for excluding classes from the instance
                prediction in the query initialization. The keys of the mapping are the names of the coarse segmentation
                heads. Defaults to :code:`None`.

        Returns: A dictionary with the following keys:
            - :code:`decoder_output`: List of the query decoder outputs. For more details, see the documentation of the
              OneFormer3D query decoder.
            - :code:`voxel_to_point`: Indices indicating to which voxel each point belongs.
            - :code:`point_to_voxel`: Indices that can be used to obtain a representative point from each voxel.

        Raises:
            ValueError: If any query initializer in :code:`query_initializers` (constructor argument) is
                :code:`"forest_former_3d"` and :code:`instance_embeddings` or :code:`semantic_labels` is :code:`None`.
            ValueError: If any query initializer in :code:`query_initializers` (constructor argument) is
                :code:`"treeiso_net"` and :code:`semantic_labels` is :code:`None`.

        Shape:
            - :code:`input_points`: :math:`(N, 3 + D_{in})`
            - :code:`backbone_features`: :math:`(N, D_{bb})`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`instance_embeddings`: :math:`(N, D_{emb})`
            - :code:`semantic_labels`: :math:`(N, C_{in})`
            - Output:
                - :code:`decoder_output`: List of length :math:`B`, where the elements are dictionaries with entries of
                  the following shapes:
                    - :code:`mask_logits`: :math:`(Q_i, V_i)`
                    - :code:`mask_scores`: :math:`(Q_i)`
                - :code:`voxel_to_point` :math:`(N)`
                - :code:`point_to_voxel` :math:`(V)`

            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of points
            | :math:`V` = number of voxels
            | :math:`N_i` = number of points in the i-th batch item
            | :math:`V_i` = number of occupied voxels in the i-th batch item
            | :math:`I_i` = number of detected instances in the i-th batch item
            | :math:`C_{in}` = number of semantic classes used for pre-filtering in the query generation
            | :math:`C_{out}` = number of semantic classes to be predicted
            | :math:`D_{in}` = number of input feature channels
            | :math:`D_{emb}` = number of feature channels of the instance embeddings used in the ForestFormer3D query
              generation
            | :math:`D_{bb}` = number of feature channels output by the backbone model
            | :math:`Q_i` = number of queries (instance and semantic queries) in the i-th batch item
        """

        batch_size = len(point_cloud_sizes)
        device = input_points.device

        min_points = torch.segment_reduce(input_points[:, :3], "min", lengths=point_cloud_sizes)
        (
            xyz_downsampled,
            _,
            downsampled_batch_indices,
            downsampled_point_cloud_sizes,
            voxel_to_point,
        ) = voxel_downsampling(
            input_points[:, :3],
            batch_indices,
            point_cloud_sizes,
            self.voxel_size,
            start=min_points,
        )

        sorting_indices = torch.argsort(voxel_to_point)
        voxel_batch_indices = voxel_to_point[sorting_indices]

        selected_indices = random_sampling(
            torch.arange(len(input_points), dtype=torch.long, device=device)[sorting_indices],
            batch_indices=voxel_batch_indices,
            point_cloud_sizes=torch.bincount(voxel_batch_indices, minlength=len(xyz_downsampled)),
            new_point_cloud_sizes=torch.ones(len(xyz_downsampled), dtype=torch.long, device=device),
        )
        downsampled_features = backbone_features[selected_indices]
        if instance_embeddings is not None:
            downsampled_instance_embeddings = instance_embeddings[selected_indices]
        else:
            downsampled_instance_embeddings = None
        downsampled_semantic_labels: Dict[Optional[str], torch.Tensor] = {}
        if semantic_labels is not None:
            for query_initializer_type, semantic_head_name in zip(
                self.query_initializer_types, self.query_initializer_semantic_masking
            ):
                if (
                    semantic_head_name is not None
                    and semantic_head_name not in downsampled_semantic_labels
                    and query_initializer_type != "tree_x"  # tree X uses full resolution labels
                ):
                    downsampled_semantic_labels[semantic_head_name] = majority_voting(
                        semantic_labels[semantic_head_name][sorting_indices], voxel_batch_indices
                    )

        voxel_indices = (xyz_downsampled // self.voxel_size).to(torch.long)

        queries_list: List[List[torch.Tensor]] = []
        voxel_query_indices_list: List[Optional[List[torch.Tensor]]] = []

        num_queries_per_initializer: List[Dict[str, int]] = [{} for _ in range(batch_size)]

        for query_initializer_type, query_initializer, semantic_masking_head in zip(
            self.query_initializer_types, self.query_initializers, self.query_initializer_semantic_masking
        ):
            if query_initializer_type == "learned_queries":
                queries = query_initializer(downsampled_point_cloud_sizes)
                voxel_query_indices = None
            elif query_initializer_type == "voxel_sampling":
                queries, voxel_query_indices = query_initializer(  # pylint: disable=too-many-function-args
                    downsampled_features,
                    voxel_indices,
                    downsampled_batch_indices,
                    downsampled_point_cloud_sizes,
                )
            elif query_initializer_type == "crown_top":
                queries, voxel_query_indices = query_initializer(
                    downsampled_features,
                    xyz_downsampled,
                    downsampled_batch_indices,
                    downsampled_point_cloud_sizes,
                    semantic_labels=downsampled_semantic_labels.get(semantic_masking_head),
                )
            elif query_initializer_type == "forest_former_3d":
                if instance_embeddings is None:
                    raise ValueError("Instance embeddings must be provided for ForestFormer3D query initialization.")

                other_query_indices: Optional[List[torch.Tensor]] = None

                if any(query_indices_list is not None for query_indices_list in voxel_query_indices_list):
                    other_query_indices_list: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
                    for query_indices_list in voxel_query_indices_list:
                        if query_indices_list is None:
                            continue

                        for batch_idx in range(batch_size):
                            other_query_indices_list[batch_idx].append(query_indices_list[batch_idx])
                    other_query_indices = [
                        torch.cat(other_query_indices_list[batch_idx]) for batch_idx in range(batch_size)
                    ]

                queries, voxel_query_indices = query_initializer(
                    downsampled_features,
                    downsampled_instance_embeddings,
                    downsampled_batch_indices,
                    downsampled_point_cloud_sizes,
                    semantic_labels=downsampled_semantic_labels.get(semantic_masking_head),
                    input_xyz=xyz_downsampled,
                    other_query_indices=other_query_indices,
                )
            elif query_initializer_type == "treeiso_net":
                if semantic_labels is None:
                    raise ValueError("Semantic labels must be provided for TreeisoNet query initialization.")
                queries, voxel_query_indices = query_initializer(
                    xyz_downsampled,
                    downsampled_features,
                    downsampled_semantic_labels.get(semantic_masking_head),
                    downsampled_batch_indices,
                    downsampled_point_cloud_sizes,
                )
            elif query_initializer_type == "tree_x":
                selected_semantic_labels = None
                if semantic_labels is not None and semantic_masking_head is not None:
                    selected_semantic_labels = semantic_labels[semantic_masking_head]

                queries, voxel_query_indices = query_initializer(
                    downsampled_features,
                    input_points[:, :3],
                    xyz_downsampled,
                    point_cloud_sizes,
                    downsampled_point_cloud_sizes,
                    semantic_labels=selected_semantic_labels,
                )
            else:
                raise ValueError(f"Unknown query initializer type: {query_initializer_type}")

            for batch_idx in range(batch_size):
                num_queries_per_initializer[batch_idx][query_initializer_type] = num_queries_per_initializer[
                    batch_idx
                ].get(query_initializer_type, 0) + (len(queries[batch_idx]) - self.num_classes)

            queries_list.append(queries)
            voxel_query_indices_list.append(voxel_query_indices)

        queries, voxel_query_indices = self._merge_queries(queries_list, voxel_query_indices_list, batch_size)

        if self._use_voxel_coordinates:
            decoder_inputs = torch.cat([downsampled_features, xyz_downsampled], dim=-1)
        else:
            decoder_inputs = downsampled_features

        decoder_output = self.decoder(
            torch.split(decoder_inputs, downsampled_point_cloud_sizes.cpu().tolist()), queries
        )

        voxel_to_point_list = []
        semantic_segmentation = []

        for batch_idx in range(batch_size):
            batch_mask = batch_indices == batch_idx
            batch_voxel_to_point = voxel_to_point[batch_mask]
            batch_voxel_to_point = batch_voxel_to_point - batch_voxel_to_point.min()
            voxel_to_point_list.append(batch_voxel_to_point)

            semantic_segmentation.append(
                self._predict_semantic(
                    decoder_output["mask_logits"][batch_idx][-self.num_classes :, :], batch_voxel_to_point
                )
            )

        return {
            "semantic_segmentation": torch.cat(semantic_segmentation, dim=0),
            "decoder_output": decoder_output,
            "voxel_to_point": voxel_to_point,
            "point_to_voxel": selected_indices,
            "voxel_query_indices": voxel_query_indices,
            "num_queries_per_initializer": num_queries_per_initializer,
        }

    def remap_target(
        self,
        target: torch.Tensor,
        batch_indices: torch.Tensor,
        labeling_types: Optional[List[str]] = None,
    ) -> torch.Tensor:
        r"""
        Remaps semantic targets to the label space predicted by this head. Labels that cannot be remapped
        are set to the head's unlabeled class ID and are ignored by the loss.

        Args:
            target: Target tensor to remap.
            batch_indices: Indices assigning each point in :code:`target` to a batch item.
            labeling_types: Labeling type of each batch item for heterogeneous-label datasets. If :code:`None`, the
                targets are assumed to already use the full detailed label space.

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
        if self._remap_classes_transform is None:
            return target

        return cast(
            torch.Tensor,
            self._remap_classes_transform(
                target,
                labeling_types=labeling_types,
                batch_indices=batch_indices,
                allow_partial_labels=self._allow_partial_labels,
            ),
        )

    def compute_loss(  # pylint: disable=too-many-locals, too-many-positional-arguments
        self,
        oneformer_3d_output: Dict[
            str,
            Union[
                Optional[torch.Tensor],
                List[torch.Tensor],
                Dict[str, Union[List[torch.Tensor], List[Dict[str, List[torch.Tensor]]]]],
            ],
        ],
        target_semantic_classes: torch.Tensor,
        target_instance_ids: torch.Tensor,
        target_instance_size_ratios: List[Dict[int, float]],
        batch_indices: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Computes the loss for the OneFormer3D head.

        Args:
            oneformer_3d_output: Output from the OneFormer3DHead forward pass. See the documentation of the forward
                method for more details.
            target_semantic_classes: Ground truth semantic classes for each point.
            target_instance_ids: Ground truth instance IDs for each point.
            target_instance_size_ratios: List of dictionaries (one for each batch item) mapping each target instance ID
                to the ratio of its points inside the current point cloud tile to its total number of points.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.

        Returns:
            Total loss value.

        Shape:
            - :code:`target_semantic_classes`: :math:`(N)`
            - :code:`target_instance_ids`: :math:`(N)`
            - :code:`target_instance_size_ratios`: List of length :math:`(B)`
            - :code:`batch_indices`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """

        target_instance_ids_voxels = majority_voting(
            target_instance_ids, cast(torch.Tensor, oneformer_3d_output["voxel_to_point"])
        )
        target_semantic_classes_voxels = majority_voting(
            target_semantic_classes, cast(torch.Tensor, oneformer_3d_output["voxel_to_point"])
        )

        unique_batch_indices = batch_indices.unique()
        decoder_output = oneformer_3d_output["decoder_output"]

        # Compute losses for final decoder output
        (
            semantic_loss,
            instance_bce_loss,
            instance_dice_loss,
            instance_score_loss,
            final_layer_matches,
        ) = self._compute_decoder_losses(
            cast(List[torch.Tensor], decoder_output["mask_logits"]),  # type: ignore[index, call-overload]
            cast(List[torch.Tensor], decoder_output["scores"]),  # type: ignore[index, call-overload]
            target_instance_ids,
            target_instance_ids_voxels,
            target_semantic_classes,
            target_semantic_classes_voxels,
            target_instance_size_ratios,
            batch_indices,
            batch_indices[oneformer_3d_output["point_to_voxel"]],  # type: ignore[index]
            unique_batch_indices,
            cast(torch.Tensor, oneformer_3d_output["voxel_to_point"]),
            cast(List[torch.Tensor], oneformer_3d_output["voxel_query_indices"]),
        )

        # If there are auxiliary outputs, add their losses as well
        if (
            "auxiliary_outputs" in decoder_output  # type: ignore[operator]
            and decoder_output["auxiliary_outputs"] is not None  # type: ignore[index, call-overload]
        ):
            for auxilary_layer_output in decoder_output["auxiliary_outputs"]:  # type: ignore[index, call-overload]
                aux_sem_loss, aux_bce_loss, aux_dice_loss, aux_score_loss, _ = self._compute_decoder_losses(
                    cast(List[torch.Tensor], auxilary_layer_output["mask_logits"]),  # type: ignore[index]
                    cast(List[torch.Tensor], auxilary_layer_output["scores"]),  # type: ignore[index]
                    target_instance_ids,
                    target_instance_ids_voxels,
                    target_semantic_classes,
                    target_semantic_classes_voxels,
                    target_instance_size_ratios,
                    batch_indices,
                    batch_indices[oneformer_3d_output["point_to_voxel"]],  # type: ignore[index]
                    unique_batch_indices,
                    cast(torch.Tensor, oneformer_3d_output["voxel_to_point"]),
                    cast(List[torch.Tensor], oneformer_3d_output["voxel_query_indices"]),
                    instance_matches=None if self._rematch_auxiliary_layers else final_layer_matches,
                )
                semantic_loss = semantic_loss + aux_sem_loss
                instance_bce_loss = instance_bce_loss + aux_bce_loss
                instance_dice_loss = instance_dice_loss + aux_dice_loss
                instance_score_loss = instance_score_loss + aux_score_loss

        total_semantic_loss = self._semantic_loss_weight * semantic_loss
        total_instance_loss = (
            self._instance_bce_loss_weight * instance_bce_loss
            + self._instance_dice_loss_weight * instance_dice_loss
            + self._instance_score_loss_weight * instance_score_loss
        )
        total_loss = total_semantic_loss + total_instance_loss

        return total_loss

    def get_instance_proposals(  # pylint: disable=too-many-locals
        self,
        oneformer_3d_output: Dict[
            str,
            Union[
                Optional[torch.Tensor],
                List[torch.Tensor],
                Dict[str, Union[List[torch.Tensor], List[Dict[str, List[torch.Tensor]]]]],
            ],
        ],
        batch_indices: torch.Tensor,
        return_mask_probabilities: bool = False,
        return_query_scores: bool = False,
        **kwargs,  # pylint: disable=unused-argument
    ) -> Tuple[
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        List[Optional[torch.Tensor]],
        List[Optional[torch.Tensor]],
    ]:
        r"""
        Returns instance instance masks for each.

        Args:
            oneformer_3d_output: Output from the OneFormer3DHead forward pass. See the documentation of the forward
                method for more details.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            return_mask_probabilities: Whether probabilistic instance masks should be returned.
            return_query_scores: Whether quality scores for all instance queries should be returned, including those
                discarded during filtering.

        Returns: A tuple with the following elements:
            - :code:`instance_masks_binary`: Binary instance masks.
            - :code:`instance_scores`: Predicted instance quality scores.
            - :code:`selected_query_indices`: Query indices corresponding to the returned instance masks.
            - :code:`instance_mask_probabilities`: List of probabilistic instance masks per batch item. If
                :code:`return_mask_probabilities` is :code:`False`, :code:`None` is returned instead.
            - :code:`query_scores`: Predicted query scores for all instance queries per batch item, including queries
              discarded during filtering. If :code:`return_query_scores` is :code:`False`, :code:`None` is returned
              instead.

        Shape:
            - :attr:`batch_indices`: :math:`(N)`
            - Output:
                - :code:`instance_proposals`: List of length :math:`B` with elements of shape :math:`(I_i, N_i)`.
                - :code:`instance_scores`: List of length :math:`B` with elements of shape :math:`(I_i)`.
                - :code:`selected_query_indices`: List of length :math:`B` with elements of shape :math:`(I_i)`.
                - :code:`instance_mask_probabilities`: List of length :math:`B` with elements of shape
                  :math:`(I_i, N_i)`.
                - :code:`query_scores`: List of length :math:`B` with elements of shape :math:`(Q_i)`.

              |
              | where
              |
              | :math:`B` = batch size
              | :math:`N` = number of points
              | :math:`I_i` = number of instances belonging to the i-th batch item
              | :math:`N_i` = number of points belonging to the i-th batch item
              | :math:`Q_i` = number of queries for the i-th batch item
        """
        instance_masks_binary = []
        instance_scores = []
        instance_mask_probabilities: List[Optional[torch.Tensor]] = []
        selected_query_indices = []
        query_scores: List[Optional[torch.Tensor]] = []

        for batch_idx in batch_indices.unique(sorted=True):
            batch_mask_indices = torch.where(batch_indices == batch_idx)[0]
            batch_voxel_to_point = cast(torch.Tensor, oneformer_3d_output["voxel_to_point"])[batch_mask_indices]
            batch_voxel_to_point = batch_voxel_to_point - batch_voxel_to_point.min()

            batch_mask_logits = cast(
                List[torch.Tensor],
                oneformer_3d_output["decoder_output"]["mask_logits"],  # type: ignore[index, call-overload]
            )[batch_idx]
            batch_mask_logits = batch_mask_logits[: -self.num_classes, :]
            batch_scores = oneformer_3d_output["decoder_output"]["scores"][  # type: ignore[index, call-overload]
                batch_idx
            ]

            batch_scores = torch.clamp(batch_scores[: -self.num_classes], 0, 1)
            if return_query_scores:
                batch_query_scores = self._normalize_instance_scores(batch_scores.squeeze(-1), batch_mask_logits)
                query_scores.append(batch_query_scores)
            else:
                query_scores.append(None)

            instance_masks, current_instance_scores, selected_indices, instance_mask_probs = self._predict_instances(
                batch_mask_logits,
                batch_scores,
                batch_voxel_to_point,
                return_mask_probabilities=return_mask_probabilities,
            )

            # remove empty masks
            valid_mask = instance_masks.any(dim=1)
            instance_masks_binary.append(instance_masks[valid_mask])
            instance_scores.append(current_instance_scores[valid_mask])
            selected_query_indices.append(selected_indices[valid_mask])

            if instance_mask_probs is None:
                instance_mask_probabilities.append(None)
            else:
                instance_mask_probabilities.append(instance_mask_probs[valid_mask])

        return instance_masks_binary, instance_scores, selected_query_indices, instance_mask_probabilities, query_scores

    def get_instance_masks(
        self, instance_ids: torch.Tensor, selected_instance_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Converts a tensor of per-point/per-voxel instance IDs into binary masks for each valid instance.

        Args:
            instance_ids: Per-point instance IDs.
            selected_instance_ids: IDs of the instances for which to create binary masks. If not provided, masks for
                all valid instances are returned.


        Returns: Tuple with the following elements:
            - :code:`instance_masks`: Binary masks for each valid instance.
            - :code:`instance_ids`: Instance ID for each instance in the output. If :code:`selected_instance_ids` is
              provided, this tensor is just passed through.

        Shape:
            - :code:`instance_ids`: :math:`(N)`
            - :code:`selected_instance_ids`: `(I)`
            - Output:
                - :code:`instance_masks` :math:`(I, N)`
                - :code:`instance_ids` :math:`(I)`

            | where
            |
            | :math:`N` = number of points/voxels
            | :math:`I` = number of selected/valid instances
        """

        if selected_instance_ids is None:
            unique_instance_ids = torch.unique(instance_ids, sorted=True)
            valid_instance_mask = unique_instance_ids != self._invalid_instance_id
            if self._unlabeled_instance_id is not None:
                valid_instance_mask = torch.logical_and(
                    valid_instance_mask, unique_instance_ids != self._unlabeled_instance_id
                )
            selected_instance_ids = cast(torch.Tensor, unique_instance_ids[valid_instance_mask])

        if len(selected_instance_ids) == 0:
            return (
                torch.empty((0, len(instance_ids)), dtype=torch.bool, device=instance_ids.device),
                selected_instance_ids,
            )

        instance_masks = instance_ids.unsqueeze(0) == selected_instance_ids.unsqueeze(1)

        return instance_masks, selected_instance_ids

    def _compute_iou(
        self,
        predicted_masks: torch.Tensor,
        target_masks: torch.Tensor,
        target_size_ratios: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Computes the Intersection over Union (IoU) for pairs of predicted and target masks.

        Args:
            predicted_masks: Predicted binary masks.
            target_masks: Target binary masks.
            target_size_ratios: Ratio between the points inside the current point cloud tile and the total points for
                each target instance. If provided, is used to compute the total number of points belonging to a target
                instance, including points outside the current point cloud tile. If not provided, the target sizes are
                computed from :code:`target_masks`, considering only points inside the current point cloud tile.

        Returns:
            IoU score for each mask pair

        Shape:
            - :code:`predicted_masks`: :math:`(I, N)`
            - :code:`target_masks`: :math:`(I, N)`
            - :code:`target_size_ratios`: :math:`(I)`
            - Output: (I)

            | where
            |
            | :math:`N` = number of points
            | :math:`I` = number of instance pairs
        """
        intersection = (predicted_masks * target_masks).sum(dim=1)

        target_sizes = target_masks.sum(dim=1).to(intersection.dtype)

        if target_size_ratios is not None:
            target_sizes = target_sizes / target_size_ratios

        union = predicted_masks.sum(dim=1) + target_sizes - intersection

        return intersection / (union + 1e-6)

    def _compute_matched_losses(
        self,
        predicted_masks: torch.Tensor,
        target_masks: torch.Tensor,
        scores: torch.Tensor,
        target_size_ratios: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        r"""
        Compute mask and score losses for matched pairs of instance queries and ground-truth instances.

        Args:
            predicted_masks: Predicted mask logits for matched instance queries.
            target_masks: Ground-truth masks for matched instances.
            scores: Predicted confidence scores for matched instance queries.
            target_size_ratios: Ratio between the points inside the current point cloud tile and the total points for
                each target instance.

        Returns:
            Tuple of three tensors:
                instance_bce_loss: Binary cross-entropy loss for masks
                instance_dice_loss: Dice loss for masks
                score_loss: MSE loss for confidence scores. The score loss is only computed for predicted masks whose
                    IoU with the corresponding target mask is larger than :math:`0.5`. If no predicted mask has a
                    sufficient IoU, :code:`None` is returned for the score loss.

        Shape:
            - :code:`predicted_masks`: :math:`(M, N)`
            - :code:`target_masks`: :math:`(M, N)`
            - :code:`scores`: :math:`(M, 1)`
            - :code:`target_size_ratios`: :math:`(M)`
            - Output:
                - :code:`instance_bce_loss`: Scalar
                - :code:`instance_dice_loss`: Scalar
                - :code:`score_loss`: Scalar or :code:`None`

            | where
            |
            | :math:`M` = number of matched pairs of instance queries and ground-truth instances
            | :math:`N` = number of points/voxels
        """
        target_masks_float = target_masks.to(dtype=predicted_masks.dtype)
        instance_bce_loss = self._instance_bce_loss(predicted_masks, target_masks_float)
        instance_dice_loss = self._instance_dice_loss(predicted_masks, target_masks_float)

        with torch.no_grad():
            predicted_masks_binary = (predicted_masks.sigmoid() >= 0.5).to(predicted_masks.dtype)
            ious = self._compute_iou(predicted_masks_binary, target_masks_float, target_size_ratios)

        keep = ious > self.score_loss_iou_threshold
        scores = scores.flatten()
        if keep.any():
            score_loss = F.mse_loss(scores[keep], ious[keep])
        else:
            score_loss = None

        return instance_bce_loss, instance_dice_loss, score_loss

    def _compute_matches(
        self,
        predicted_mask_logits: torch.Tensor,
        target_instance_masks: torch.Tensor,
        voxel_query_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Computes matches between predicted and ground-truth instance masks using the configured matcher.

        Args:
            predicted_mask_logits: Predicted mask logits for instance queries on the voxel level.
            target_instance_masks: Ground truth instance masks on the voxel level.
            voxel_query_indices: Indices of the voxels from which the queries were initialized. Must be provided
                if :code:`matcher_type` is :code:`"sparse"` or :code:`"one2many"`.

        Returns:
            Tuple:
                query_indices: Indices of the instance queries that were matched to a ground-truth instance.
                target_indices: Indices of matched ground-truth instances that were matched to an instance query.

        Shape:
            - :code:`predicted_mask_logits`: :math:`(Q, V)`
            - :code:`target_instance_masks`: :math:`(I, V)`
            - :code:`voxel_query_indices`: :math:`(Q)` (optional)
            - Output tuple:
                - :code:`query_indices`: :math:`(M,)`
                - :code:`target_indices`: :math:`(M,)`

            | where
            |
            | :math:`I` = number of ground-truth instances
            | :math:`M` = number of matched pairs of instance queries and ground-truth instances
            | :math:`V` = number of voxels
            | :math:`Q` = number of instance queries

        Raises:
            ValueError: If :code:`voxel_query_indices` is :code:`None` and sparse or one2many matching is used.
        """
        if self.matcher_type == "hungarian":
            return cast(HungarianMatcher, self.matcher)(predicted_mask_logits, target_instance_masks)

        if voxel_query_indices is not None:
            matching_masks = target_instance_masks[:, voxel_query_indices]  # (I, Q)
        else:
            raise ValueError(f"voxel_query_indices must be provided for {self.matcher_type} matcher.")

        if self.matcher_type == "sparse":
            return cast(SparseMatcher, self.matcher)(
                predicted_mask_logits, target_instance_masks, matching_masks=matching_masks
            )

        return cast(One2ManyMatcher, self.matcher)(matching_masks)

    def _labeled_instance_mask(self, target_instance_ids: torch.Tensor) -> torch.Tensor:
        r"""
        Returns a mask selecting points or voxels with valid instance labels. Points or voxels with
        :code:`unlabeled_instance_id` are excluded because their instance labels are unknown and they should therefore
        not be treated as negative examples for any target instance.

        Args:
            target_instance_ids: Instance ID for each point or voxel.

        Returns:
            Boolean mask indicating which points or voxels have valid labels.

        Shape:
            - :code:`target_instance_ids`: :math:`(N)`
            - Output: :math:`(N)`

            | where
            |
            | :math:`N` = number of points or voxels
        """

        if self._unlabeled_instance_id is None:
            return torch.ones_like(target_instance_ids, dtype=torch.bool)

        return target_instance_ids != self._unlabeled_instance_id

    def _prepare_matching_inputs(
        self,
        predicted_mask_logits: torch.Tensor,
        target_instance_masks: torch.Tensor,
        labeled_voxel_mask: torch.Tensor,
        voxel_query_indices: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        r"""
        Filters inputs for instance matching to only include labeled voxels and remaps query indices accordingly.
        Queries initialized from unlabeled voxels are dropped, and :code:`original_query_indices` maps matched query
        indices back to the original query tensor.

        Args:
            predicted_mask_logits: Predicted mask logits for instance queries on the voxel level.
            target_instance_masks: Ground-truth binary instance masks on the voxel level.
            labeled_voxel_mask: Boolean mask indicating voxels with valid labels.
            voxel_query_indices: Indices of the voxels from which queries were initialized. Required for sparse and
                one-to-many matching and unused for Hungarian matching.

        Returns:
            Tuple with the following elements:
            - Filtered predicted mask logits.
            - Filtered target instance masks.
            - Voxel query indices with regard to the filtered masks, or :code:`None` if no query indices were provided.
            - Original query indices for the retained queries, or :code:`None` if no query indices were provided.

        Shape:
            - :code:`predicted_mask_logits`: :math:`(Q, V)`
            - :code:`target_instance_masks`: :math:`(I, V)`
            - :code:`labeled_voxel_mask`: :math:`(V)`
            - :code:`voxel_query_indices`: :math:`(Q)` or :code:`None`

            | where
            |
            | :math:`Q` = number of instance queries
            | :math:`V` = number of voxels
            | :math:`I` = number of target instances
        """

        predicted_mask_logits = predicted_mask_logits[:, labeled_voxel_mask]
        target_instance_masks = target_instance_masks[:, labeled_voxel_mask]

        if voxel_query_indices is None:
            return (predicted_mask_logits, target_instance_masks, None, None)

        old_to_new_voxel_indices = torch.full_like(labeled_voxel_mask, fill_value=-1, dtype=torch.long)
        num_labeled_voxels = int(labeled_voxel_mask.sum().item())
        old_to_new_voxel_indices[labeled_voxel_mask] = torch.arange(
            num_labeled_voxels, dtype=torch.long, device=labeled_voxel_mask.device
        )

        labeled_query_mask = labeled_voxel_mask[voxel_query_indices]
        original_query_indices = torch.arange(
            len(voxel_query_indices), dtype=torch.long, device=voxel_query_indices.device
        )
        original_query_indices = original_query_indices[labeled_query_mask]

        predicted_mask_logits = predicted_mask_logits[labeled_query_mask]
        voxel_query_indices = old_to_new_voxel_indices[voxel_query_indices[labeled_query_mask]]

        return (
            predicted_mask_logits,
            target_instance_masks,
            voxel_query_indices,
            original_query_indices,
        )

    def _compute_instance_loss_batch_item(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        target_instance_ids_points: torch.Tensor,
        target_instance_ids_voxels: torch.Tensor,
        predicted_mask_logits_voxels: torch.Tensor,
        instance_scores: torch.Tensor,
        target_size_ratios: Dict[int, float],
        voxel_query_indices: Optional[torch.Tensor],
        voxel_to_point: torch.Tensor,
        *,
        instance_matches: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        r"""
        Computes instance segmentation losses for a single batch item.

        Args:
            target_instance_ids_points: Ground truth instance IDs for each point.
            target_instance_ids_voxels: Ground truth instance IDs for each voxel.
            predicted_mask_logits_voxels: Predicted instance mask logits on the voxel level.
            instance_scores: Confidence scores for all predicted instances.
            target_size_ratios: Dictionary mapping target instance IDs to the ratio of its points inside the current
                point cloud tile to its total number of points.
            voxel_query_indices: Indices of the voxels from which the queries were initialized. Must be provided
                if :code:`matcher_type` is :code:`"sparse"` or :code:`"one2many"`.
            voxel_to_point: Indices indicating to which voxel each point belongs.
            instance_matches: Precomputed matches of predicted and ground-truth instances from final layer (should be
                provided when computing the loss for auxiliary layers). The first tensor in the tuple is expected to
                contain the indices of the matched predicted instances and the second tensor the indices of the
                corresponding ground-truth instances. If set to :code:`None`, the matching is computed from the
                input instance masks. Defaults to :code:`None`.

        Returns: A tuple with the following elements:
                instance_bce_loss: Binary cross-entropy loss (or :code:`None` if no target instances are present).
                instance_dice_loss: Dice loss (or :code:`None` if no target instances are present).
                score_loss: MSE loss for confidence scores (or :code:`None` if no target instances are present).
                matches: Tuple of indices of the matched pairs of predicted and ground-truth instances (or :code:`None`
                    if no target instances are present).

        Shape:
            - :code:`target_instance_ids_points`: :math:`(N)`
            - :code:`target_instance_ids_voxels`: :math:`(V)`
            - :code:`predicted_mask_logits_voxels`: :math:`(Q, V)`
            - :code:`instance_scores`: :math:`(Q)`
            - :code:`target_size_ratios`: Dictionary of size :math:`(T)`
            - :code:`voxel_query_indices`: :math:`(Q)`
            - :code:`voxel_to_point`: :math:`(N)`
            - :code:`instance_matches`: Tuple of two tensors of shape :math:`(M,)` (optional)
            - Output:
                - :code:`instance_bce_loss`: Scalar or :code:`None`
                - :code:`instance_dice_loss`: Scalar or :code:`None`
                - :code:`score_loss`: Scalar or :code:`None`
                - :code:`matches`: Tuple of two tensors of shape :math:`(M,)` or :code:`None`

            | where
            |
            | :math:`Q` = number of predicted instances
            | :math:`M` = number of matched pairs of instance queries and ground-truth instances
            | :math:`N` = number of points
            | :math:`V` = number of voxels
            | :math:`V` = number of target instances
        """

        target_instance_masks_voxels, target_instance_ids = self.get_instance_masks(target_instance_ids_voxels)
        labeled_voxel_mask = self._labeled_instance_mask(target_instance_ids_voxels)

        if len(target_instance_masks_voxels) == 0:
            return None, None, None, None

        # Reuse precomputed matches (from final layer) for auxilary losses when provided
        if instance_matches is not None:
            query_indices, target_indices = instance_matches
        else:
            (
                filtered_predicted_mask_logits,
                filtered_target_instance_masks,
                filtered_voxel_query_indices,
                original_query_indices,
            ) = self._prepare_matching_inputs(
                predicted_mask_logits_voxels,
                target_instance_masks_voxels,
                labeled_voxel_mask,
                voxel_query_indices,
            )
            query_indices, target_indices = self._compute_matches(
                filtered_predicted_mask_logits,
                filtered_target_instance_masks,
                filtered_voxel_query_indices,
            )
            if original_query_indices is not None:
                query_indices = original_query_indices[query_indices]

        target_size_ratios_tensor = torch.tensor(
            [target_size_ratios[instance_id.item()] for instance_id in target_instance_ids],
            dtype=predicted_mask_logits_voxels.dtype,
            device=target_instance_ids.device,
        )

        if len(query_indices) > 0 and len(target_indices) > 0:
            if self.compute_loss_on_point_level:
                del target_instance_masks_voxels
                supervised_point_mask = self._labeled_instance_mask(target_instance_ids_points)
                predicted_mask_logits_points = predicted_mask_logits_voxels[query_indices][:, voxel_to_point]
                predicted_mask_logits_points = predicted_mask_logits_points[:, supervised_point_mask]
                target_masks_points, _ = self.get_instance_masks(
                    target_instance_ids_points[supervised_point_mask],
                    target_instance_ids[target_indices],
                )

                instance_bce_loss, instance_dice_loss, score_loss = self._compute_matched_losses(
                    predicted_mask_logits_points,
                    target_masks_points,
                    instance_scores[query_indices],
                    target_size_ratios_tensor[target_indices],
                )
            else:
                predicted_mask_logits_matched_voxels = predicted_mask_logits_voxels[query_indices]
                predicted_mask_logits_matched_voxels = predicted_mask_logits_matched_voxels[:, labeled_voxel_mask]
                target_masks_voxels = target_instance_masks_voxels[target_indices][:, labeled_voxel_mask]
                instance_bce_loss, instance_dice_loss, score_loss = self._compute_matched_losses(
                    predicted_mask_logits_matched_voxels,
                    target_masks_voxels,
                    instance_scores[query_indices],
                    target_size_ratios_tensor[target_indices],
                )
            return instance_bce_loss, instance_dice_loss, score_loss, (query_indices, target_indices)

        return None, None, None, None

    def _compute_decoder_losses(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        mask_logits: List[torch.Tensor],
        scores: List[torch.Tensor],
        target_instance_ids_points: torch.Tensor,
        target_instance_ids_voxels: torch.Tensor,
        target_semantic_classes_points: torch.Tensor,
        target_semantic_classes_voxels: torch.Tensor,
        target_instance_size_ratios: List[Dict[int, float]],
        batch_indices_points: torch.Tensor,
        batch_indices_voxels: torch.Tensor,
        unique_batch_indices: torch.Tensor,
        voxel_to_point: torch.Tensor,
        voxel_query_indices: Optional[List[torch.Tensor]],
        *,
        instance_matches: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    ]:
        r"""
        Computes all losses for a decoder output (either from the final layer or an auxiliary layer).

        Args:
            mask_logits: Predicted mask logits (instance and semantic masks) for all batches at the voxel level.
            scores: Confidence scores for each predicted mask for all batches.
            target_instance_ids_points: Ground truth instance IDs for each point.
            target_instance_ids_voxels: Ground truth instance IDs for each voxel.
            target_semantic_classes_points: Ground truth semantic classes for each point.
            target_semantic_classes_voxels: Ground truth semantic classes for each voxel.
            target_instance_size_ratios: List of dictionaries (one for each batch item) mapping each target instance ID
                to the ratio of its points inside the current point cloud tile to its total number of points.
            batch_indices_points: Indices indicating to which input point cloud each point in the batch belongs.
            batch_indices_voxels: Indices indicating to which input point cloud each voxel in the batch belongs.
            unique_batch_indices: Unique batch indices in the input.
            voxel_to_point: Indices indicating to which voxel each point belongs.
            voxel_query_indices: Indices of the voxels from which the queries were initialized for all batches.
            instance_matches: Optional precomputed matches of predicted and ground-truth instances from final layer
                (should be provided when computing the loss for auxiliary layers). The list is expected to contain, for
                each batch, a tuple where the first tensor contains the indices of the matched predicted instances and
                the second tensor the indices of the corresponding ground-truth instances. If set to :code:`None`, the
                matching is computed from the input instance masks. Defaults to :code:`None`.

        Returns:
            Tuple:
                semantic_loss: Average semantic segmentation loss for the batch.
                instance_bce_loss: Average binary cross-entropy loss for the instance masks in the batch.
                instance_dice_loss: Average Dice loss for the instance masks in the batch.
                score_loss: Average confidence score loss for the batch.
                matches: List of tuples containing, for each batch item, the indices of the matched pairs of
                    predicted and ground-truth instances (or :code:`None` if no target instances are present).

        Shape:
            - :code:`mask_logits`: List of length :math:`B`, each of shape :math:`(Q_i + C, V_i)`
            - :code:`scores`: List of length :math:`B`, each of shape :math:`(Q_i + C, 1)`
            - :code:`target_instance_ids_points`: :math:`(N)`
            - :code:`target_instance_ids_voxels`: :math:`(V)`
            - :code:`target_semantic_classes_points`: :math:`(N)`
            - :code:`target_semantic_classes_voxels`: :math:`(V)`
            - :code:`target_instance_size_ratios`: List of length :math:`(B)`
            - :code:`batch_indices_points`: :math:`(N)`
            - :code:`batch_indices_voxels`: :math:`(V)`
            - :code:`unique_batch_indices`: :math:`(B)`
            - :code:`voxel_to_point`: :math:`(N)`
            - :code:`voxel_query_indices`: List of length :math:`B`, each of shape :math:`(Q_i)` (optional)
            - :code:`instance_matches`: List of length :math:`B`, each containing a tuple of two tensors of shape
                :math:`(M_i,)` (optional)
            - Output:
                - :code:`semantic_loss`: Scalar
                - :code:`instance_bce_loss`: Scalar
                - :code:`instance_dice_loss`: Scalar
                - :code:`score_loss`: Scalar
                - :code:`matches`: List of length :math:`B`, each containing a tuple of two tensors of shape
                  :math:`(M_i,)` or :code:`None`

            | where
            |
            | :math:`B` = batch size
            | :math:`Q_i` = number of predicted instances / instance queries for the i-th batch item
            | :math:`C` = number of semantic classes
            | :math:`V_i` = number of voxels in the i-th batch item
            | :math:`N` = number of points
            | :math:`V` = number of voxels
            | :math:`M_i` = number of matched pairs of instance queries and ground-truth instances for the i-th batch
            | item
        """
        instance_bce_losses = []
        instance_dice_losses = []
        score_losses = []
        matches = []

        device = batch_indices_points.device

        semantic_maks_logits = torch.cat(
            [mask_logits[batch_idx][-self.num_classes :, :].T for batch_idx in unique_batch_indices]
        )

        if self.compute_loss_on_point_level:
            semantic_loss = self._semantic_loss(semantic_maks_logits[voxel_to_point], target_semantic_classes_points)
        else:
            semantic_loss = self._semantic_loss(semantic_maks_logits, target_semantic_classes_voxels)

        for batch_idx in unique_batch_indices:
            batch_mask_points = torch.nonzero(batch_indices_points == batch_idx, as_tuple=False).flatten()
            batch_mask_voxels = torch.nonzero(batch_indices_voxels == batch_idx, as_tuple=False).flatten()
            batch_voxel_to_point = voxel_to_point[batch_mask_points]
            batch_voxel_to_point = batch_voxel_to_point - batch_voxel_to_point.min()

            batch_voxel_query_indices = voxel_query_indices[batch_idx] if voxel_query_indices is not None else None
            batch_instance_matches = instance_matches[batch_idx] if instance_matches is not None else None

            batch_instance_bce_loss, batch_instance_dice_loss, batch_score_loss, batch_matches = (
                self._compute_instance_loss_batch_item(
                    target_instance_ids_points[batch_mask_points],
                    target_instance_ids_voxels[batch_mask_voxels],
                    mask_logits[batch_idx][: -self.num_classes, :],
                    scores[batch_idx][: -self.num_classes],
                    target_instance_size_ratios[batch_idx.item()],
                    batch_voxel_query_indices,
                    batch_voxel_to_point,
                    instance_matches=batch_instance_matches,
                )
            )

            matches.append(batch_matches)
            if batch_matches is not None:
                instance_bce_losses.append(cast(torch.Tensor, batch_instance_bce_loss))
                instance_dice_losses.append(cast(torch.Tensor, batch_instance_dice_loss))
                if batch_score_loss is not None:
                    score_losses.append(batch_score_loss)

        if len(score_losses) > 0:
            score_loss = torch.mean(torch.stack(score_losses))
        else:
            score_loss = torch.tensor(0, dtype=torch.float, device=device)

        if len(instance_bce_losses) > 0 and len(instance_dice_losses) > 0:
            instance_bce_loss = torch.stack(instance_bce_losses).mean()
            instance_dice_loss = torch.stack(instance_dice_losses).mean()
        else:
            instance_bce_loss = torch.tensor(0, dtype=torch.float, device=device)
            instance_dice_loss = torch.tensor(0, dtype=torch.float, device=device)

        return semantic_loss, instance_bce_loss, instance_dice_loss, score_loss, matches
