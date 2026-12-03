"""Query initialiaztion for Oneformer3D as used in the Forestformer3D architecture."""

__all__ = ["ForestFormer3DQueryInitializer"]

from typing import cast, Dict, List, Literal, Optional, Tuple

import numpy as np
import numpy.typing as npt
import torch
from pointtree.operations import create_digital_terrain_model, distance_to_dtm
from torch import nn
from torch_cluster import fps

from pointtorch.operations.torch import make_labels_consecutive

from pointtorch_dev.operations.torch import farthest_point_sampling
from ._crown_top_query_initializer import CrownTopQueryInitializer


class ForestFormer3DQueryInitializer(nn.Module):  # pylint: disable=too-many-instance-attributes
    """
    Query initializer used in the Forestformer3D architecture proposed in `Xiang, Binbin, et al. "ForestFormer3D: A \
    Unified Framework for End-to-End Segmentation of Forest LiDAR 3D Point Clouds." arXiv preprint arXiv:2506.16991 \
    (2025). <https://doi.org/10.48550/arXiv.2506.16991>`__.

    The initializer supports two query sampling modes:
    1. Standard FPS over all candidate points.
    2. Stratified sampling where sampling is separated by understory and overstory layer. 
    
    Both approaches can be combined with adaptive sampling strategies:
    1. Adaptive sampling where the number of queries is adjusted to the estimated understory density. For stratified
        sampling, this adjusts only the samples from the understory layer, while keeping the number of samples from
        the overstory layer constant.
    2. Adaptive sampling where the number of queries is adjusted to the number of detected crown tops. For stratified
        sampling, this adjusts only the samples from the overstory layer, while keeping the number of samples from
        the understory layer constant.

    Args:
        input_channels: Number of input feature channels.
        embedding_dim: Number of feature channels of the query embeddings to learn.
        num_classes: Number of semantic classes for which to generate queries.
        num_instance_queries: Number of instance queries to generate when no adaptive configuration is used.
        class_to_id: Mapping of class names to numeric class IDs as used by the input semantic labels. Must be
            provided if target, terrain, or understory classes are configured.
        target_classes: Names of semantic classes whose points should be considered for query generation. If not
            specified, all points are considered.
        terrain_classes: Names of semantic classes whose points are used to construct the terrain model.
        understory_classes: Optional semantic classes to consider when computing understory density. If omitted,
            :code:`target_classes` are used when available and otherwise all points are considered.
        min_num_understory_queries: Minimum number of instance/understory queries when adaptive query allocation based
            on understory density is enabled.
        max_num_understory_queries: Maximum number of instance/understory queries when adaptive query allocation based
            on understory density is enabled.
        num_understory_queries: Fixed number of queries to sample below :code:`understory_max_height`. Ignored when
            adaptive understory query counts are enabled.
        num_overstory_queries: Fixed number of queries to sample at or above :code:`understory_max_height`.
        adaptive_num_overstory_queries: Whether to determine the number of overstory queries from crown
            top detection instead of using :code:`num_overstory_queries`.
        understory_density_min_height: Minimum height above terrain used to estimate understory density.
        understory_density_max_height: Maximum height above terrain used to estimate understory density.
        understory_max_height: Height threshold used to separate understory and overstory layers.
        understory_density_grid_size: Grid size used for estimating understory density.
        overstory_crown_top_grid_size: Grid size used for crown-top detection when dynamic overstory counting is
            enabled.
        overstory_min_distance_crown_tops: Minimum horizontal distance between detected crown tops used for dynamic
            overstory counting.
        overstory_min_points_crown_detection: Minimum number of points required in a canopy-height-model cell for
            dynamic overstory crown-top detection.
        overstory_min_tree_height: Minimum local-maxima height used for dynamic overstory crown-top detection.
        overstory_smooth_canopy_height_model: Whether to smooth the canopy height model for dynamic overstory crown-top
            detection.
        overstory_smooth_sigma: Gaussian smoothing sigma used for dynamic overstory crown-top detection.
        fps_distance_metric: Distance metric used for FPS: :code:`"euclidean"` or :code:`"cosine"`.

    Raises:
        ValueError: If target, terrain, or understory classes are configured without :code:`class_to_id`.
        ValueError: If an invalid FPS distance metric is specified.
        ValueError: If only one of :code:`min_num_understory_queries` and :code:`max_num_understory_queries` is set.
        ValueError: If the adaptive query-count configuration is incomplete or invalid.
        ValueError: If the stratified understory/overstory configuration is incomplete or invalid.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, too-many-branches, too-many-statements
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        num_instance_queries: int,
        *,
        class_to_id: Optional[Dict[str, int]] = None,
        target_classes: Optional[List[str]] = None,
        terrain_classes: Optional[List[str]] = None,
        understory_classes: Optional[List[str]] = None,
        min_num_understory_queries: Optional[int] = None,
        max_num_understory_queries: Optional[int] = None,
        num_understory_queries: Optional[int] = None,
        num_overstory_queries: Optional[int] = None,
        adaptive_num_overstory_queries: bool = False,
        understory_density_min_height: Optional[float] = None,
        understory_density_max_height: Optional[float] = None,
        understory_max_height: Optional[float] = None,
        understory_density_grid_size: Optional[float] = None,
        overstory_crown_top_grid_size: float = 0.2,
        overstory_min_distance_crown_tops: float = 2,
        overstory_min_points_crown_detection: float = 50,
        overstory_min_tree_height: float = 2.5,
        overstory_smooth_canopy_height_model: bool = True,
        overstory_smooth_sigma: float = 1,
        fps_distance_metric: Literal["euclidean", "cosine"] = "euclidean",
        **kwargs,
    ):
        super().__init__()

        self._dtm_k = 400
        self._dtm_p = 1
        self._dtm_grid_resolution = 0.25

        if class_to_id is None and (target_classes or terrain_classes or understory_classes):
            raise ValueError("class_to_id must be provided if target, terrain, or understory classes are set.")

        self.target_class_ids: Optional[torch.Tensor]
        if target_classes is not None:
            target_class_ids = [cast(Dict[str, int], class_to_id)[class_name] for class_name in target_classes]
            self.register_buffer("target_class_ids", torch.tensor(target_class_ids, dtype=torch.long))
        else:
            self.target_class_ids = None

        self.terrain_class_ids: Optional[npt.NDArray[np.int64]]
        if terrain_classes is not None:
            terrain_class_ids = [cast(Dict[str, int], class_to_id)[class_name] for class_name in terrain_classes]
            self.terrain_class_ids = np.array(terrain_class_ids, dtype=np.int64)
        else:
            self.terrain_class_ids = None

        self.understory_class_ids: Optional[npt.NDArray[np.int64]]
        if understory_classes is not None:
            understory_class_ids = [cast(Dict[str, int], class_to_id)[class_name] for class_name in understory_classes]
            self.understory_class_ids = np.array(understory_class_ids, dtype=np.int64)
        else:
            self.understory_class_ids = None

        if fps_distance_metric not in ("euclidean", "cosine"):
            raise ValueError(
                f"Unsupported fps_distance_metric '{fps_distance_metric}'. "
                + "Available metrics: 'euclidean', 'cosine'."
            )

        self._adaptive_num_instance_queries = (min_num_understory_queries is not None) or (
            max_num_understory_queries is not None
        )
        if self._adaptive_num_instance_queries and (
            min_num_understory_queries is None or max_num_understory_queries is None
        ):
            raise ValueError(
                "min_num_understory_queries and max_num_understory_queries must be specified together if either is set."
            )

        self.num_instance_queries = num_instance_queries
        self._use_height_stratification = (
            num_understory_queries is not None or num_overstory_queries is not None or understory_max_height is not None
        )
        self._fps_distance_metric = fps_distance_metric
        self._min_num_understory_queries = min_num_understory_queries
        self._max_num_understory_queries = max_num_understory_queries
        self._num_understory_queries = num_understory_queries
        self._num_overstory_queries = num_overstory_queries
        self._adaptive_num_overstory_queries = adaptive_num_overstory_queries
        self._understory_density_min_height = understory_density_min_height
        self._understory_density_max_height = understory_density_max_height
        self._understory_density_grid_size = understory_density_grid_size
        self._understory_max_height = understory_max_height
        self._crown_top_counter: Optional[CrownTopQueryInitializer] = None

        if self._adaptive_num_instance_queries:
            if min_num_understory_queries is None or max_num_understory_queries is None:
                raise ValueError(
                    "min_num_understory_queries and max_num_understory_queries must be provided if "
                    + "adaptive query counts are enabled."
                )
            if min_num_understory_queries < 0 or max_num_understory_queries <= 0:
                raise ValueError("min_num_understory_queries and max_num_understory_queries must be positive.")
            if min_num_understory_queries > max_num_understory_queries:
                raise ValueError("min_num_understory_queries must not be greater than max_num_understory_queries.")
            if (
                terrain_classes is None
                or understory_density_min_height is None
                or understory_density_max_height is None
                or understory_density_grid_size is None
            ):
                raise ValueError(
                    "terrain_classes, understory_density_min_height, understory_density_max_height, and "
                    + "understory_density_grid_size must be provided if adaptive query counts are enabled."
                )
            if understory_density_min_height < 0:
                raise ValueError("understory_density_min_height must be positive")
            if understory_density_min_height >= understory_density_max_height:
                raise ValueError("understory_density_min_height must be smaller than understory_density_max_height.")
            if understory_density_grid_size <= 0:
                raise ValueError("understory_density_grid_size must be positive.")

        if self._use_height_stratification:
            if terrain_classes is None:
                raise ValueError("terrain_classes must be provided when using understory/overstory query sampling.")
            if understory_max_height is None:
                raise ValueError(
                    "understory_max_height must be provided when using understory/overstory query sampling."
                )
            if understory_max_height < 0:
                raise ValueError("understory_max_height must be non-negative.")
            if not adaptive_num_overstory_queries and (num_overstory_queries is None or num_overstory_queries < 0):
                raise ValueError(
                    "num_overstory_queries must be provided and non-negative when using understory/overstory sampling."
                )
            if not self._adaptive_num_instance_queries and (
                num_understory_queries is None or num_understory_queries < 0
            ):
                raise ValueError(
                    "num_understory_queries must be provided and non-negative when adaptive understory query counts "
                    + "are not configured."
                )
        if adaptive_num_overstory_queries:
            self._crown_top_counter = CrownTopQueryInitializer(
                input_channels=1,
                embedding_dim=1,
                num_classes=1,
                grid_size=overstory_crown_top_grid_size,
                min_distance_crown_tops=overstory_min_distance_crown_tops,
                min_points_crown_detection=overstory_min_points_crown_detection,
                min_tree_height=overstory_min_tree_height,
                smooth_canopy_height_model=overstory_smooth_canopy_height_model,
                smooth_sigma=overstory_smooth_sigma,
                include_crown_data_in_query=False,
            )

        self.query_projection = nn.Sequential(
            nn.Linear(input_channels, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.query_embedding = nn.Embedding(num_classes, embedding_dim)

    def _create_terrain_model(
        self,
        xyz: npt.NDArray[np.float32],
        semantic_labels: npt.NDArray[np.int64],
    ) -> Tuple[Optional[npt.NDArray], Optional[npt.NDArray]]:
        """
        Creates a digital terrain model from terrain-class points when enough terrain points are available.

        Args:
            xyz: Point coordinates.
            semantic_labels: Semantic class IDs corresponding to :code:`xyz`.

        Returns:
            Tuple of DTM grid and offset, or :code:`(None, None)` if no DTM can be constructed and the caller should
            fall back to using the minimum z-coordinate as terrain estimate.
        """
        if len(xyz) == 0 or self.terrain_class_ids is None:
            return None, None

        terrain_points = xyz[np.isin(semantic_labels, self.terrain_class_ids)]
        if len(terrain_points) > self._dtm_k:
            dtm, dtm_offset = create_digital_terrain_model(
                terrain_points,
                k=self._dtm_k,
                p=self._dtm_p,
                grid_resolution=self._dtm_grid_resolution,
                voxel_size=None,
            )
            return dtm, dtm_offset

        return None, None

    def _compute_height_above_terrain(
        self,
        xyz: npt.NDArray[np.float32],
        semantic_labels: npt.NDArray[np.int64],
    ) -> npt.NDArray[np.float32]:
        """
        Computes the height of each point above the terrain.

        A DTM is used when sufficient terrain points are available. Otherwise, the minimum z-coordinate of the point
        cloud is used as a fallback terrain estimate.

        Args:
            xyz: Point coordinates.
            semantic_labels: Semantic class IDs corresponding to :code:`xyz`.

        Returns:
            Height above terrain for each input point.
        """
        if len(xyz) == 0:
            return np.empty((0,), dtype=np.float32)

        dtm, dtm_offset = self._create_terrain_model(xyz, semantic_labels)
        if dtm is not None and dtm_offset is not None:
            heights = distance_to_dtm(xyz, dtm, dtm_offset, self._dtm_grid_resolution)
            return np.asarray(heights, dtype=np.float32)

        min_z = xyz[:, 2].min()
        return np.asarray(xyz[:, 2] - min_z, dtype=np.float32)

    def _compute_understory_density(  # pylint: disable=too-many-locals
        self,
        xyz: npt.NDArray[np.float32],
        semantic_labels: npt.NDArray[np.int64],
        heights_above_terrain: Optional[npt.NDArray[np.float32]] = None,
    ) -> float:
        """
        Estimates understory density using the configured height layer above the terrain.

        Candidate points are selected by semantics, filtered to the configured understory height interval, and
        projected to a horizontal grid. Density is computed as the fraction of occupied grid cells.

        Args:
            xyz: Point coordinates.
            semantic_labels: Semantic class IDs corresponding to :code:`xyz`.
            heights_above_terrain: Optional precomputed heights above terrain for :code:`xyz`.

        Returns:
            Estimated understory density in the range :math:`[0, 1]`.

        Shape:
            - :code:`xyz`: :math:`(N, 3)`
            - :code:`semantic_labels`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """
        if len(xyz) == 0:
            return 0.0

        if self.understory_class_ids is not None:
            understory_indices = np.flatnonzero(np.isin(semantic_labels, self.understory_class_ids))
        elif self.target_class_ids is not None:
            understory_indices = np.flatnonzero(np.isin(semantic_labels, self.target_class_ids.cpu().numpy()))
        else:
            understory_indices = np.arange(len(semantic_labels), dtype=np.int64)

        if len(understory_indices) == 0:
            return 0.0

        if heights_above_terrain is None:
            heights_above_terrain = self._compute_height_above_terrain(xyz, semantic_labels)
        understory_xyz = xyz[understory_indices]
        understory_heights = heights_above_terrain[understory_indices]

        understory_mask = np.logical_and(
            understory_heights >= cast(float, self._understory_density_min_height),
            understory_heights < cast(float, self._understory_density_max_height),
        )
        if not understory_mask.any():
            return 0.0

        xy = xyz[:, :2]
        min_xy = xy.min(axis=0)
        grid_size = cast(float, self._understory_density_grid_size)

        grid_indices_total = np.floor((xy - min_xy) / grid_size).astype(np.int64)
        num_cells = len(np.unique(grid_indices_total, axis=0, sorted=False))

        understory_xy = understory_xyz[understory_mask, :2]
        grid_indices_understory = np.floor((understory_xy - min_xy) / grid_size).astype(np.int64)
        num_understory_cells = len(np.unique(grid_indices_understory, axis=0, sorted=False))

        return 0.0 if num_cells == 0 else num_understory_cells / num_cells

    def _compute_num_understory_queries(
        self,
        xyz: torch.Tensor,
        semantic_labels: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        heights_above_terrain: Optional[List[npt.NDArray[np.float32]]] = None,
    ) -> torch.Tensor:
        """
        Computes the number of understory queries by interpolating between :code:`min_num_understory_queries` and
        :code:`max_num_understory_queries` based on the understory density.

        Args:
            xyz: xyz-coordinates of the input points.
            semantic_labels: Semantic labels to be used to select terrain points for constructing the digital
                terrain model.
            point_cloud_sizes: Number of points in each batch item.
            heights_above_terrain: Optional precomputed heights above terrain for each batch item.

        Returns:
            Number of understory queries for each batch item.

        Shape:
            - :code:`xyz`: :math:`(N, 3)`
            - :code:`semantic_labels`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - Output: :math:`(B)`

            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of points
        """

        xyz_list = list(torch.split(xyz, point_cloud_sizes.tolist()))
        semantic_labels_list = list(torch.split(semantic_labels, point_cloud_sizes.tolist()))
        query_counts = []
        min_queries = cast(int, self._min_num_understory_queries)
        max_queries = cast(int, self._max_num_understory_queries)

        for batch_idx, (batch_xyz, batch_semantic_labels) in enumerate(zip(xyz_list, semantic_labels_list)):
            density = self._compute_understory_density(
                batch_xyz.cpu().numpy().astype(np.float32),
                batch_semantic_labels.cpu().numpy().astype(np.int64),
                heights_above_terrain=None if heights_above_terrain is None else heights_above_terrain[batch_idx],
            )
            density = np.clip(density, 0, 0.5) / 0.5
            query_counts.append(
                int(np.clip(np.ceil(min_queries + density * (max_queries - min_queries)), min_queries, max_queries))
            )

        return torch.tensor(query_counts, dtype=torch.long, device=xyz.device)

    def _compute_num_overstory_queries(
        self,
        xyz: npt.NDArray[np.float32],
    ) -> int:
        """
        Computes the number of overstory queries by detecting crown tops.

        Args:
            xyz: Overstory point coordinates.

        Returns:
            Number of detected crown tops.
        """
        if len(xyz) == 0:
            return 0

        crown_top_counter = cast(CrownTopQueryInitializer, self._crown_top_counter)

        _, _, _, _, crown_top_indices = crown_top_counter.compute_crown_top_positions(xyz, semantic_segmentation=None)

        return len(crown_top_indices)

    def _sample_candidate_indices(
        self,
        embeddings: torch.Tensor,
        candidate_indices: torch.Tensor,
        num_queries: int,
        initialization: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Samples query indices from a given candidate set using FPS.

        Args:
            embeddings: Embeddings used as the FPS feature space.
            candidate_indices: Indices of candidate points within :code:`embeddings`.
            num_queries: Number of new queries to sample.
            initialization: Optional indices that are treated as already selected and excluded from the returned
                samples.

        Returns:
            Selected indices with respect to :code:`embeddings`.
        """
        if len(candidate_indices) == 0 or num_queries <= 0:
            return torch.empty((0,), dtype=torch.long, device=embeddings.device)

        candidate_initialization = None
        if initialization is not None and len(initialization) > 0:
            initialization_mask = torch.isin(candidate_indices, initialization)
            candidate_initialization = torch.nonzero(initialization_mask, as_tuple=False).flatten()
            if len(candidate_initialization) == 0:
                candidate_initialization = None

        num_queries = min(
            num_queries,
            max(0, len(candidate_indices) - (0 if candidate_initialization is None else len(candidate_initialization))),
        )
        if num_queries <= 0:
            return torch.empty((0,), dtype=torch.long, device=embeddings.device)

        selected_candidate_indices = farthest_point_sampling(
            embeddings[candidate_indices],
            k=num_queries,
            initialization=candidate_initialization,
            include_initialization_in_output=False,
            distance_metric=self._fps_distance_metric,
        )

        return candidate_indices[selected_candidate_indices]

    def forward(  # pylint: disable=too-many-locals, too-many-positional-arguments, too-many-branches, too-many-statements
        self,
        backbone_features: torch.Tensor,
        instance_embeddings: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        semantic_labels: Optional[torch.Tensor] = None,
        input_xyz: Optional[torch.Tensor] = None,
        other_query_indices: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Generate queries using the ForestFormer3D initializer.

        Depending on the configuration, queries are sampled either from all candidate points or separately from
        understory and overstory strata. When stratification is enabled, point heights above terrain are computed using
        the same DTM/min-z fallback logic used for understory density estimation. If adaptive understory query counts
        are configured, they override :code:`num_understory_queries`.

        Args:
            backbone_features: Features used to construct query embeddings.
            instance_embeddings: Embeddings used as the FPS feature space.
            batch_indices: Batch-item index for each input point.
            point_cloud_sizes: Number of points in each batch item.
            semantic_labels: Semantic class IDs. Required when target classes, adaptive query counts, or stratified
                understory/overstory sampling are configured.
            input_xyz: Point coordinates. Required when adaptive query counts or stratified understory/overstory
                sampling are configured.
            other_query_indices: Indices already selected by previous query initializers. These are treated as FPS
                initialization points and are excluded from newly sampled queries.

        Returns:
            Tuple with:
            - Query tensors per batch item, with semantic queries appended at the end.
            - Selected instance-query point indices per batch item.

        Raises:
            ValueError: If semantic labels or input coordinates are required by the current configuration but not
                provided.
        """
        device = backbone_features.device
        batch_size = len(point_cloud_sizes)
        xyz_list: Optional[List[torch.Tensor]] = None
        semantic_labels_list: Optional[List[torch.Tensor]] = None
        heights_above_terrain_list: Optional[List[npt.NDArray[np.float32]]] = None

        requires_heights_above_terrain = self._adaptive_num_instance_queries or self._use_height_stratification
        if requires_heights_above_terrain:
            if input_xyz is None:
                raise ValueError(
                    "input_xyz must be provided if adaptive query counts or understory/overstory sampling is"
                    + " enabled."
                )
            if semantic_labels is None:
                raise ValueError(
                    "Semantic segmentation labels must be provided if adaptive query counts or "
                    + "understory/overstory sampling is enabled."
                )
            input_xyz = cast(torch.Tensor, input_xyz)
            semantic_labels = cast(torch.Tensor, semantic_labels)
            xyz_list = list(torch.split(input_xyz, point_cloud_sizes.tolist()))
            semantic_labels_list = list(torch.split(semantic_labels, point_cloud_sizes.tolist()))
            heights_above_terrain_list = [
                self._compute_height_above_terrain(
                    batch_xyz.cpu().numpy().astype(np.float32),
                    batch_semantic_labels.cpu().numpy().astype(np.int64),
                )
                for batch_xyz, batch_semantic_labels in zip(xyz_list, semantic_labels_list)
            ]

        if self.target_class_ids is not None and semantic_labels is None:
            raise ValueError("Semantic segmentation labels must be provided if target class IDs are specified.")

        if self._adaptive_num_instance_queries:
            understory_query_counts = self._compute_num_understory_queries(
                cast(torch.Tensor, input_xyz),
                cast(torch.Tensor, semantic_labels),
                point_cloud_sizes,
                heights_above_terrain=heights_above_terrain_list,
            )
        elif self._use_height_stratification:
            understory_query_counts = torch.full(
                (batch_size,),
                fill_value=(
                    cast(int, self._num_understory_queries)
                    if self._num_understory_queries is not None
                    else self.num_instance_queries
                ),
                dtype=torch.long,
                device=device,
            )
        else:
            understory_query_counts = torch.full(
                (batch_size,),
                fill_value=self.num_instance_queries,
                dtype=torch.long,
                device=device,
            )

        overstory_query_counts = torch.zeros((batch_size,), dtype=torch.long, device=device)
        if self._use_height_stratification and not self._adaptive_num_overstory_queries:
            overstory_query_counts.fill_(cast(int, self._num_overstory_queries))

        if self.target_class_ids is not None:
            filter_mask = torch.isin(cast(torch.Tensor, semantic_labels), cast(torch.Tensor, self.target_class_ids))
            filtered_indices = torch.where(filter_mask)[0]
            filtered_batch_indices = batch_indices[filtered_indices]
            filtered_point_cloud_sizes = torch.bincount(filtered_batch_indices, minlength=batch_size)
        else:
            filter_mask = torch.ones(len(batch_indices), dtype=torch.bool, device=device)
            filtered_indices = torch.arange(len(batch_indices), dtype=torch.long, device=device)
            filtered_batch_indices = batch_indices
            filtered_point_cloud_sizes = point_cloud_sizes

        if self._adaptive_num_overstory_queries:
            for batch_idx in range(batch_size):
                if filtered_point_cloud_sizes[batch_idx] == 0:
                    continue

                batch_item_mask = torch.nonzero(batch_indices == batch_idx, as_tuple=False).flatten()
                batch_filter_mask = filter_mask[batch_item_mask]
                filtered_indices_batch_item = torch.arange(
                    int(point_cloud_sizes[batch_idx].item()), dtype=torch.long, device=device
                )[batch_filter_mask]
                batch_xyz = cast(List[torch.Tensor], xyz_list)[batch_idx].cpu().numpy().astype(np.float32)
                if self._use_height_stratification:
                    batch_heights = cast(List[npt.NDArray[np.float32]], heights_above_terrain_list)[batch_idx]
                    filtered_heights = torch.from_numpy(batch_heights).to(device=device)[filtered_indices_batch_item]
                    overstory_candidate_indices = filtered_indices_batch_item[
                        filtered_heights >= cast(float, self._understory_max_height)
                    ]
                    candidate_xyz = batch_xyz[overstory_candidate_indices.cpu().numpy()]
                else:
                    candidate_xyz = batch_xyz[filtered_indices_batch_item.cpu().numpy()]

                overstory_query_counts[batch_idx] = self._compute_num_overstory_queries(candidate_xyz)

        total_query_counts = understory_query_counts + overstory_query_counts
        non_empty_batch_items = filtered_point_cloud_sizes != 0
        if (
            self._adaptive_num_instance_queries
            or self._use_height_stratification
            or self._adaptive_num_overstory_queries
        ):
            non_empty_batch_items = torch.logical_and(non_empty_batch_items, total_query_counts > 0)

        num_non_empty_batch_items = int(non_empty_batch_items.sum().item())
        if num_non_empty_batch_items == 0:
            queries = [self.query_embedding.weight.clone() for _ in range(batch_size)]
            selected_indices_list = [torch.empty((0,), dtype=torch.long, device=device) for _ in range(batch_size)]
            return queries, selected_indices_list

        use_fast_fps = (
            other_query_indices is None
            and self._fps_distance_metric == "euclidean"
            and not self._use_height_stratification
        )
        if use_fast_fps:
            fast_fps_mask = non_empty_batch_items[filtered_batch_indices]
            fast_fps_indices = filtered_indices[fast_fps_mask]
            fast_fps_batch_indices = filtered_batch_indices[fast_fps_mask]
            sampling_ratios = torch.minimum(
                total_query_counts[non_empty_batch_items].to(torch.float)
                / filtered_point_cloud_sizes[non_empty_batch_items].to(torch.float),
                torch.ones(num_non_empty_batch_items, dtype=torch.float, device=device),
            )

            selected_indices_torch = fps(
                instance_embeddings[fast_fps_indices],
                cast(torch.Tensor, make_labels_consecutive(fast_fps_batch_indices)),
                ratio=sampling_ratios,
            )
            selected_indices_torch = fast_fps_indices[selected_indices_torch]

            num_samples_per_batch_item = torch.bincount(batch_indices[selected_indices_torch], minlength=batch_size)
            instance_queries = self.query_projection(backbone_features[selected_indices_torch])
            instance_queries_list = list(torch.split(instance_queries, num_samples_per_batch_item.cpu().tolist()))
            selected_indices_list = list(torch.split(selected_indices_torch, num_samples_per_batch_item.cpu().tolist()))
            batch_boundaries = torch.cumsum(point_cloud_sizes, dim=0)

            queries = []
            for batch_idx in range(batch_size):
                queries.append(torch.cat((instance_queries_list[batch_idx], self.query_embedding.weight), dim=0))
                if batch_idx > 0:
                    selected_indices_list[batch_idx] = (
                        selected_indices_list[batch_idx] - batch_boundaries[batch_idx - 1]
                    )
            return queries, selected_indices_list

        queries = []
        selected_indices_list = []

        for batch_idx in range(batch_size):
            if not non_empty_batch_items[batch_idx]:
                queries.append(self.query_embedding.weight.clone())
                selected_indices_list.append(torch.empty((0,), dtype=torch.long, device=device))
                continue

            batch_item_mask = torch.nonzero(batch_indices == batch_idx, as_tuple=False).flatten()
            batch_backbone_features = backbone_features[batch_item_mask]
            batch_instance_embeddings = instance_embeddings[batch_item_mask]
            batch_filter_mask = filter_mask[batch_item_mask]
            filtered_indices_batch_item = torch.arange(
                int(point_cloud_sizes[batch_idx].item()), dtype=torch.long, device=device
            )[batch_filter_mask]

            initialization = None
            if other_query_indices is not None:
                initialization = other_query_indices[batch_idx]

            if self._use_height_stratification:
                batch_heights = cast(List[npt.NDArray[np.float32]], heights_above_terrain_list)[batch_idx]
                filtered_heights = torch.from_numpy(batch_heights).to(device=device)[filtered_indices_batch_item]

                understory_candidate_indices = filtered_indices_batch_item[
                    filtered_heights < cast(float, self._understory_max_height)
                ]
                overstory_candidate_indices = filtered_indices_batch_item[
                    filtered_heights >= cast(float, self._understory_max_height)
                ]

                selected_understory = self._sample_candidate_indices(
                    batch_instance_embeddings,
                    understory_candidate_indices,
                    int(understory_query_counts[batch_idx].item()),
                    initialization=initialization,
                )
                selected_overstory = self._sample_candidate_indices(
                    batch_instance_embeddings,
                    overstory_candidate_indices,
                    int(overstory_query_counts[batch_idx].item()),
                    initialization=initialization,
                )
                selected_indices_batch_item = torch.cat((selected_understory, selected_overstory))
            else:
                selected_indices_batch_item = self._sample_candidate_indices(
                    batch_instance_embeddings,
                    filtered_indices_batch_item,
                    int(total_query_counts[batch_idx].item()),
                    initialization=initialization,
                )

            selected_indices_list.append(selected_indices_batch_item)
            if len(selected_indices_batch_item) == 0:
                queries.append(self.query_embedding.weight.clone())
            else:
                instance_queries = self.query_projection(batch_backbone_features[selected_indices_batch_item])
                queries.append(torch.cat((instance_queries, self.query_embedding.weight), dim=0))

        return queries, selected_indices_list
