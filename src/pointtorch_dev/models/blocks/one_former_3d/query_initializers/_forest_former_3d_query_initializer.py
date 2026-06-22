"""Query initialiaztion for Oneformer3D as used in the Forestformer3D architecture."""

__all__ = ["ForestFormer3DQueryInitializer"]

from typing import Any, cast, Dict, List, Literal, Optional, Tuple

import numpy as np
import numpy.typing as npt
import torch
from pointtree.operations import create_digital_terrain_model, distance_to_dtm
from torch import nn
from torch_cluster import fps

from pointtorch.operations.torch import make_labels_consecutive
from pointtorch_dev.operations.torch import farthest_point_sampling


class ForestFormer3DQueryInitializer(nn.Module):
    """
    Query initializer used in the Forestformer3D architecture proposed in `Xiang, Binbin, et al. "ForestFormer3D: A \
    Unified Framework for End-to-End Segmentation of Forest LiDAR 3D Point Clouds." arXiv preprint arXiv:2506.16991 \
    (2025). <https://doi.org/10.48550/arXiv.2506.16991>`__

    Args:
        input_channels: Number of input feature channels.
        embedding_dim: Number of feature channels of the query embeddings to learn.
        num_classes: Number of semantic classes for which to generate queries.
        num_instance_queries: Number of instances queries to generate.
        class_to_id: Mapping of class names to numeric class IDs as used the input semantic labels. Must be provided
            if :code:`target_classes` is not :code:`None`.
        target_classes: Names of the semantic classes (referring to the input semantic labels) of classes whose
            points should be used for the query generation. If not specified, all points are considered for query
            generation.
        adaptive_num_instance_queries: Whether the number of instance queries should be dynamically adjusted to the
            estimated understory density. If set :code:`False`, :code:`num_instance_queries` are generated. Otherwise,
            the number instance queries is obtained by linearly interpolating between :code:`min_num_instance_queries`
            and :code:`max_num_instance_queries` based on the estimated understory density.
        terrain_classes: Names of the semantic classes (referring to the input semantic labels) of classes whose
            points should be used for constructing the terrain model when code:`adaptive_num_instance_queries` is
            :code:`True`. Required if :code:`adaptive_num_instance_queries` is :code:`True` and ignored otherwise.
        min_num_instance_queries: Numer of instance queries to generate when :code:`adaptive_num_instance_queries` is
            :code:`True` and the estimated understory density is zero (minimum). Required if
            :code:`adaptive_num_instance_queries` is :code:`True` and ignored otherwise.
        max_num_instance_queries: Numer of instance queries to generate when :code:`adaptive_num_instance_queries` is
            :code:`True` and the estimated understory density is one (maximum). Required if
            :code:`adaptive_num_instance_queries` is :code:`True` and ignored otherwise.
        understory_density_min_height: Minimum height above the terrain of the point cloud layer that is used to
            estimate the understory density when :code:`adaptive_num_instance_queries` is :code:`True`. Required if
            :code:`adaptive_num_instance_queries` is :code:`True` and ignored otherwise.
        understory_density_max_height: Maximum height above the terrain of the point cloud layer that is used to
            estimate the understory density when :code:`adaptive_num_instance_queries` is :code:`True`. Required if
            :code:`adaptive_num_instance_queries` is :code:`True` and ignored otherwise.
        understory_density_grid_size: Size of the grid cells that are used to estimate the understory density when
            :code:`adaptive_num_instance_queries` is :code:`True`. Required if :code:`adaptive_num_instance_queries` is
            :code:`True` and ignored otherwise.
        understory_classes: Names of the semantic classes (referring to the input semantic labels) of classes whose
            points should be used for computing the understory density when code:`adaptive_num_instance_queries` is
            :code:`True`. If not set, all points belonging to :code:`target_classes` are considered for computing the
            understory density.

    Raises:
        ValueError: If :code:`target_classes`, :code:`terrain_classes`, or :code:`understory_classes` is not
            :code:`None` but :code:`id_to_class` is :code:`None`.
        ValueError: If :code:`adaptive_num_instance_queries` is :code:`True` and :code:`terrain_classes`,
            :code:`min_num_instance_queries` is :code:`None`, :code:`max_num_instance_queries`,
            :code:`understory_density_min_height`, :code:`understory_density_max_height`, or
            :code:`understory_density_grid_size` is :code:`None`.
        ValueError: If :code:`min_num_instance_queries` or :code:`max_num_instance_queries` are not a positive
            numbers or if :code:`min_num_instance_queries` is greater than :code:`max_num_instance_queries`.
        ValueError: If :code:`min_num_instance_queries` or :code:`max_num_instance_queries` are not a positive
            numbers or if :code:`min_num_instance_queries` is greater than :code:`max_num_instance_queries`.
        ValueError: If :code:`understory_density_min_height` is greater than :code:`understory_density_max_height`.
        ValueError: If :code:`understory_density_grid_size` is not a positive number.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments, too-many-locals, too-many-branches
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        num_instance_queries: int,
        *,
        class_to_id: Optional[Dict[str, int]] = None,
        target_classes: Optional[List[str]] = None,
        adaptive_num_instance_queries: bool = False,
        terrain_classes: Optional[List[str]] = None,
        understory_classes: Optional[List[str]] = None,
        min_num_instance_queries: Optional[int] = None,
        max_num_instance_queries: Optional[int] = None,
        understory_density_min_height: Optional[float] = None,
        understory_density_max_height: Optional[float] = None,
        understory_density_grid_size: Optional[float] = None,
        fps_distance_metric: Literal["euclidean", "cosine"] = "euclidean",
        **kwargs,
    ):
        super().__init__()

        if class_to_id is None and (target_classes or terrain_classes or understory_classes):
            raise ValueError("class_to_id must be provided if target, terrain, or understory classes are set.")

        self.target_class_ids: Optional[torch.Tensor]
        if target_classes is not None:

            target_class_ids = [cast(Dict[str, int], class_to_id)[class_name] for class_name in target_classes]
            self.register_buffer("target_class_ids", torch.tensor(target_class_ids, dtype=torch.long))
        else:
            self.target_class_ids = None

        self.terrain_class_ids: Optional[npt.NDArray]
        if terrain_classes is not None:
            terrain_class_ids = [cast(Dict[str, int], class_to_id)[class_name] for class_name in terrain_classes]
            self.terrain_class_ids = np.array(terrain_class_ids)
        else:
            self.terrain_class_ids = None

        self.understory_class_ids: Optional[npt.NDArray]
        if understory_classes is not None:
            understory_class_ids = [cast(Dict[str, int], class_to_id)[class_name] for class_name in understory_classes]
            self.understory_class_ids = np.array(understory_class_ids)
        else:
            self.understory_class_ids = None

        self.num_instance_queries = num_instance_queries
        self._adaptive_num_instance_queries = adaptive_num_instance_queries
        if fps_distance_metric not in ("euclidean", "cosine"):
            raise ValueError(
                f"Unsupported fps_distance_metric '{fps_distance_metric}'. "
                + "Available metrics: 'euclidean', 'cosine'."
            )
        self._fps_distance_metric = fps_distance_metric

        if self._adaptive_num_instance_queries:
            if min_num_instance_queries is None or max_num_instance_queries is None:
                raise ValueError(
                    "min_num_instance_queries and max_num_instance_queries must be provided if "
                    + "adaptive_num_instance_queries is set to True."
                )
            if min_num_instance_queries < 0 or max_num_instance_queries <= 0:
                raise ValueError("min_num_instance_queries and max_num_instance_queries must be positive.")
            if min_num_instance_queries > max_num_instance_queries:
                raise ValueError("min_num_instance_queries must not be greater than max_num_instance_queries.")
            if (
                terrain_classes is None
                or understory_density_min_height is None
                or understory_density_max_height is None
                or understory_density_grid_size is None
            ):
                raise ValueError(
                    "terrain_classes, understory_density_min_height, understory_density_max_height, and "
                    + "understory_density_grid_size must be provided if adaptive_num_instance_queries is set to True."
                )
            if understory_density_min_height < 0:
                raise ValueError("understory_density_min_height must be positive")
            if understory_density_min_height >= understory_density_max_height:
                raise ValueError("understory_density_min_height must be smaller than understory_density_max_height.")
            if understory_density_grid_size <= 0:
                raise ValueError("understory_density_grid_size must be positive.")

        self._min_num_instance_queries = min_num_instance_queries
        self._max_num_instance_queries = max_num_instance_queries
        self._understory_density_min_height = understory_density_min_height
        self._understory_density_max_height = understory_density_max_height
        self._understory_density_grid_size = understory_density_grid_size

        self.query_projection = nn.Sequential(
            nn.Linear(input_channels, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.query_embedding = nn.Embedding(num_classes, embedding_dim)

    def _compute_understory_density(  # pylint: disable=too-many-locals
        self, xyz: npt.NDArray, semantic_labels: npt.NDArray
    ) -> float:
        """
        Estimates the understory density using a simple heuristic: All points that lie in a height range between
        :code:`min_num_instance_queries` and :code:`max_num_instance_queries` above the terrain a extracted and
        projected into a horizontal grid with a cell size of :code:`understory_density_grid_size`. The proportion of
        filled grid cells is then used as an estimate of the understory density.

        Args:
            xyz: xyz-coordinates of the input points.
            semantic_labels: Semantic labels to be used to select terrain points for constructing the digital
                terrain model.

        Returns:
            Estimated understory density.

        Shape:
            - :code:`xyz`: :math:`(N, 3)`
            - :code:`semantic_labels`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """
        if len(xyz) == 0:
            return 0.0

        terrain_points = xyz[np.isin(semantic_labels, cast(npt.NDArray, self.terrain_class_ids))]

        if self.understory_class_ids is not None:
            understory_indices = np.flatnonzero(np.isin(semantic_labels, self.understory_class_ids))
            understory_xyz = xyz[understory_indices]
        elif self.target_class_ids is not None:
            understory_indices = np.flatnonzero(np.isin(semantic_labels, self.target_class_ids))
            understory_xyz = xyz[understory_indices]
        else:
            understory_xyz = xyz

        if len(understory_xyz) == 0:
            return 0.0

        dtm_kwargs: dict[str, Any] = {"k": 400, "p": 1, "grid_resolution": 0.25, "voxel_size": None}
        if len(terrain_points) > dtm_kwargs["k"]:
            dtm, dtm_offset = create_digital_terrain_model(terrain_points, **dtm_kwargs)

            dists_to_dtm = distance_to_dtm(understory_xyz, dtm, dtm_offset, cast(float, dtm_kwargs["grid_resolution"]))
        else:
            min_z = xyz[:, 2].min()
            dists_to_dtm = understory_xyz[:, 2] - min_z

        understory_mask = np.logical_and(
            dists_to_dtm >= cast(float, self._understory_density_min_height),
            dists_to_dtm < cast(float, self._understory_density_max_height),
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

        return num_understory_cells / num_cells

    def _compute_num_instance_queries(
        self,
        xyz: torch.Tensor,
        semantic_labels: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the number of instance queries by interpolating between :code:`min_num_instance_queries` and
        :code:`max_num_instance_queries` based on the understory density.

        Args:
            xyz: xyz-coordinates of the input points.
            semantic_labels: Semantic labels to be used to select terrain points for constructing the digital
                terrain model.
            point_cloud_sizes: Number of points contained in each input point cloud.

        Returns:
            Number of instance queries for each batch item.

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
        min_queries = cast(int, self._min_num_instance_queries)
        max_queries = cast(int, self._max_num_instance_queries)

        for batch_xyz, batch_semantic_labels in zip(xyz_list, semantic_labels_list):
            density = self._compute_understory_density(batch_xyz.cpu().numpy(), batch_semantic_labels.cpu().numpy())
            density = np.clip(density, 0, 0.5) / 0.5
            query_counts.append(
                int(np.clip(np.ceil(min_queries + density * (max_queries - min_queries)), min_queries, max_queries))
            )

        return torch.tensor(query_counts, dtype=torch.float, device=xyz.device)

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

        Args:
            backbone_features: Features of the input points.
            instance_embeddings: Instance embeddings of the input points.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            semantic_labels: Semantic labels to be used to exclude certain classes from the query generation. Required
                if :code:`target_classes` (constructor argument) or :code:`adaptive_num_instance_queries` is set.
            input_xyz: xyz-coordinates of the input points. Required if :code:`adaptive_num_instance_queries`
                (constructor argument) is set.
            other_query_indices: Indices of points already selected as a query by other query initializers. These points
                are used to initialize the farthest-point sampling used in this query initialier, so that these points
                are not selected as query again.

        Returns: A tuple with the following elements:
            - :code:`queries`: Query embedding vectors. The last :code:`num_classes` queries are semantic queries.
            - :code:`selected_indices_list`: Indices of selected points for instance queries.

        Shape:
            - :code:`backbone_features`: :math:`(N, D_{in})`
            - :code:`instance_embeddings`: :math:`(N, D_{emb})`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`semantic_labels`: :math:`(N)`
            - :code:`input_xyz`: :math:`(N, 3)`
            - Output:
                - :code:`queries`: List of length :math:`B` where each element has shape :math:`(Q_i + C, D_q)`,
                - :code:`selected_indices_list`: List of length :math:`B` where each element has shape :math:`(Q_i)`

            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of points
            | :math:`Q_i` = number of instance queries in the i-th batch item
            | :math:`C` = number of semantic classes
            | :math:`D_{in}` = number of input feature channels
            | :math:`D_{emb}` = number of instance embedding channels
            | :math:`D_q` = number of query embedding channels

        Raises:
            ValueError: If :code:`semantic_segmentation` is :code:`None` and :code:`target_classes` (constructor
                argument) is not :code:`None`.
            ValueError: If :code:`adaptive_num_instance_queries` (constructor argument) is :code:`True` and
                :code:`input_xyz` or :code:`semantic_labels` is :code:`None`.
        """
        device = backbone_features.device
        batch_size = len(point_cloud_sizes)

        if self._adaptive_num_instance_queries:
            if input_xyz is None:
                raise ValueError("input_xyz must be provided if adaptive_num_instance_queries is enabled.")
            if semantic_labels is None:
                raise ValueError(
                    "Semantic segmentation labels must be provided if adaptive_num_instance_queries is enabled."
                )

            num_instance_queries = self._compute_num_instance_queries(input_xyz, semantic_labels, point_cloud_sizes)
        else:
            num_instance_queries = torch.full(
                (batch_size,),
                fill_value=self.num_instance_queries,
                dtype=torch.float,
                device=device,
            )

        if self.target_class_ids is not None:
            if semantic_labels is None:
                raise ValueError("Semantic segmentation labels must be provided if target class IDs are specified.")

            filter_mask = torch.isin(semantic_labels, self.target_class_ids)
            filtered_indices = torch.where(filter_mask)[0]
            filtered_batch_indices = batch_indices[filtered_indices]
            filtered_point_cloud_sizes = torch.bincount(filtered_batch_indices, minlength=batch_size)
        else:
            filter_mask = torch.ones(len(batch_indices), dtype=torch.bool, device=device)
            filtered_indices = torch.arange(len(batch_indices), dtype=torch.long, device=device)
            filtered_batch_indices = batch_indices
            filtered_point_cloud_sizes = point_cloud_sizes

        non_empty_batch_items = filtered_point_cloud_sizes != 0
        if self._adaptive_num_instance_queries:
            non_empty_batch_items = torch.logical_and(non_empty_batch_items, num_instance_queries > 0)

        num_non_empty_batch_items = int(non_empty_batch_items.sum().item())

        if num_non_empty_batch_items == 0:
            queries = [self.query_embedding.weight.clone() for _ in range(batch_size)]
            selected_indices_list = [torch.empty((0,), dtype=torch.long, device=device) for _ in range(batch_size)]

            return queries, selected_indices_list

        queries = []
        selected_indices_list = []
        if other_query_indices is None and self._fps_distance_metric == "euclidean":
            sampling_ratios = torch.zeros(num_non_empty_batch_items, dtype=torch.float, device=device)
            sampling_ratios = torch.minimum(
                num_instance_queries[non_empty_batch_items] / filtered_point_cloud_sizes[non_empty_batch_items],
                torch.ones(num_non_empty_batch_items, dtype=torch.float, device=device),
            )

            selected_indices_torch = fps(
                instance_embeddings[filtered_indices],
                cast(torch.Tensor, make_labels_consecutive(filtered_batch_indices)),
                ratio=sampling_ratios,
            )
            selected_indices_torch = filtered_indices[selected_indices_torch]

            num_samples_per_batch_item = torch.bincount(batch_indices[selected_indices_torch], minlength=batch_size)

            instance_queries = self.query_projection(backbone_features[selected_indices_torch])
            instance_queries_list = list(torch.split(instance_queries, num_samples_per_batch_item.cpu().tolist()))

            selected_indices_list = list(torch.split(selected_indices_torch, num_samples_per_batch_item.cpu().tolist()))
            batch_boundaries = torch.cumsum(point_cloud_sizes, dim=0)

            for batch_idx in range(batch_size):
                queries.append(torch.cat((instance_queries_list[batch_idx], self.query_embedding.weight), dim=0))
                if batch_idx > 0:
                    selected_indices_list[batch_idx] = (
                        selected_indices_list[batch_idx] - batch_boundaries[batch_idx - 1]
                    )

        else:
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
                    point_cloud_sizes[batch_idx].item(), dtype=torch.long, device=device
                )[batch_filter_mask]

                initialization = None
                if other_query_indices is not None:
                    other_queries_mask = torch.zeros(
                        cast(int, point_cloud_sizes[batch_idx].item()), device=device, dtype=torch.bool
                    )
                    other_queries_mask[other_query_indices[batch_idx]] = True
                    other_queries_mask = other_queries_mask[filtered_indices_batch_item]
                    initialization = torch.nonzero(other_queries_mask, as_tuple=False).flatten()

                num_queries_batch_item = min(
                    int(num_instance_queries[batch_idx].item()),
                    max(0, len(filtered_indices_batch_item) - (0 if initialization is None else len(initialization))),
                )
                if num_queries_batch_item == 0:
                    queries.append(self.query_embedding.weight.clone())
                    selected_indices_list.append(torch.empty((0,), dtype=torch.long, device=device))
                    continue

                selected_indices_torch = farthest_point_sampling(
                    batch_instance_embeddings[filtered_indices_batch_item],
                    k=num_queries_batch_item,
                    initialization=initialization if initialization is not None and len(initialization) > 0 else None,
                    include_initialization_in_output=False,
                    distance_metric=self._fps_distance_metric,
                )
                selected_indices_batch_item = filtered_indices_batch_item[selected_indices_torch]
                selected_indices_list.append(selected_indices_batch_item)

                instance_queries = self.query_projection(batch_backbone_features[selected_indices_batch_item])
                queries.append(torch.cat((instance_queries, self.query_embedding.weight), dim=0))

        return queries, selected_indices_list
