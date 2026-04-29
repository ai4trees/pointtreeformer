"""Query initialization for OneFormer3D based on TreeIsoNet bird's-eye view grid approach."""

__all__ = ["TreeisoNetQueryInitializer"]

from typing import cast, Dict, List, Literal, Tuple

import numpy as np
import numpy.typing as npt
import scipy.ndimage
import torch
from pointtorch.operations.torch import knn_search
from torch import nn
from torch_scatter import scatter, scatter_mean  # type: ignore[attr-defined]


class TreeisoNetQueryInitializer(nn.Module):
    """
    Query initializer used in the TreeisoNet architecture proposed in `Zhouxin Xi, Dani Degenhardt "A new unified \
    framework for supervised 3D crown segmentation (TreeisoNet) using deep neural networks across airborne, UAV-borne, \
    and terrestrial laser scans." (2025). <https://doi.org/10.1016/j.ophoto.2025.100083>`__.

    Args:
        input_channels: Number of input feature channels.
        embedding_dim: Number of feature channels of the query embeddings to learn.
        num_classes: Number of semantic classes for which to generate queries.
        grid_size: Size of bird's-eye view grid cells in meters.
        class_to_id: Mapping of class names to numeric class IDs as used in the input semantic labels.
        target_classes: Names of semantic classes whose points should be used for the instance query generation,
            referring to the input semantic labels.
        max_connection_distance: Maximum connectivity distance in grid cells for connected component analysis.
        use_stem_features: Whether to include pooled stem features in the instance query embeddings.
        use_stem_positions: Whether to include the stem positions in the instance query embeddings.
        feature_pooling_method: Pooling method used to aggregate stem features per connected component: :code:`"mean"` |
            :code:`"max"` | :code:`"sum"`. Defaults to :code:`"max"`.

    Raises:
        ValueError: If :code:`target_classes` is empty.
        ValueError: If :code:`feature_pooling_method` is invalid.
        ValueError: If both :code:`use_stem_features` and :code:`use_stem_positions` are set to :code:`False`.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        grid_size: float,
        class_to_id: Dict[str, int],
        target_classes: List[str],
        max_connection_distance: float,
        *,
        use_stem_features: bool = True,
        use_stem_positions: bool = True,
        feature_pooling_method: Literal["max", "mean", "sum"] = "max",
        **kwargs,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.grid_size = grid_size
        self.max_connection_distance = max_connection_distance
        self.use_stem_features = use_stem_features
        self.use_stem_positions = use_stem_positions
        self.feature_pooling_method = feature_pooling_method

        if len(target_classes) == 0:
            raise ValueError("'target_classes' must contain at least one class.")
        if feature_pooling_method not in ["max", "mean", "sum"]:
            raise ValueError(f"Invalid feature pooling method: {feature_pooling_method}.")
        if not use_stem_features and not use_stem_positions:
            raise ValueError("Either use_stem_features or use_stem_positions must be True.")

        target_class_ids = [class_to_id[class_name] for class_name in target_classes]
        self.register_buffer("target_class_ids", torch.tensor(target_class_ids, dtype=torch.long))

        query_projection_input_channels = 0
        if use_stem_features:
            self.stem_projection = nn.Sequential(
                nn.Linear(input_channels, embedding_dim),
                nn.ReLU(),
                nn.Linear(embedding_dim, embedding_dim),
            )
            query_projection_input_channels += embedding_dim
        if use_stem_positions:
            query_projection_input_channels += 2

        self.query_projection = nn.Sequential(
            nn.Linear(query_projection_input_channels, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

        self.query_embedding = nn.Embedding(num_classes, embedding_dim)

    def _compute_grid(  # pylint: disable=too-many-locals
        self,
        stem_xyz: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Computes bird's-eye-view grids for all batch items in a single vectorized pass.

        Args:
            stem_xyz: XYZ coordinates of all stem points in the batch.
            batch_indices: Indices indicating to which batch item each point in :code:`stem_xyz` belongs.
            point_cloud_sizes: Number of stem points in each batch item.

        Returns: Tuple consisting of the following elements:
            - :code:`stem_cell_indices`: Flattened cell indices for the stem points of each batch item.
            - :code:`cell_point_counts`: Number of stem points in each grid cell for each batch item.
            - :code:`grid_sizes_x`: Number of grid cells along the x-axis for each batch item.
            - :code:`grid_sizes_y`: Number of grid cells along the y-axis for each batch item.
        """
        device = stem_xyz.device
        batch_size = len(point_cloud_sizes)

        if len(stem_xyz) == 0:
            empty_long = torch.empty((0,), dtype=torch.long, device=device)
            empty_float = torch.empty((0,), dtype=torch.float, device=device)
            return (
                [empty_long.clone() for _ in range(batch_size)],
                [empty_float.clone() for _ in range(batch_size)],
                (torch.zeros(batch_size, dtype=torch.long, device=device)),
                (torch.zeros(batch_size, dtype=torch.long, device=device)),
            )

        stem_xy = stem_xyz[:, :2]
        min_stem_xy = scatter(stem_xy, batch_indices, dim=0, dim_size=batch_size, reduce="min")
        stem_cell_indices = ((stem_xy - min_stem_xy[batch_indices]) / self.grid_size).floor().long()

        max_cell_indices = scatter(stem_cell_indices, batch_indices, dim=0, dim_size=batch_size, reduce="max")
        grid_sizes_x = max_cell_indices[:, 0] + 1
        grid_sizes_y = max_cell_indices[:, 1] + 1

        empty_batch_mask = point_cloud_sizes == 0
        grid_sizes_x[empty_batch_mask] = 0
        grid_sizes_y[empty_batch_mask] = 0

        num_cells_per_batch_item = grid_sizes_x * grid_sizes_y
        cell_offsets = torch.cat(
            (torch.zeros((1), dtype=torch.long, device=device), torch.cumsum(num_cells_per_batch_item, dim=0)[:-1])
        )
        stem_cell_indices = stem_cell_indices[:, 0] * grid_sizes_y[batch_indices] + stem_cell_indices[:, 1]
        global_cell_indices = stem_cell_indices + cell_offsets[batch_indices]

        if int(num_cells_per_batch_item.sum().item()) > 0:
            cell_point_counts = torch.bincount(
                global_cell_indices, minlength=int(num_cells_per_batch_item.sum().item())
            )
        else:
            cell_point_counts = torch.empty((0,), dtype=torch.long, device=device)

        stem_cell_indices_list = list(torch.split(stem_cell_indices, point_cloud_sizes.cpu().tolist()))
        cell_point_counts_list = list(torch.split(cell_point_counts, num_cells_per_batch_item.cpu().tolist()))

        return stem_cell_indices_list, cell_point_counts_list, grid_sizes_x, grid_sizes_y

    def _connected_component_analysis(
        self,
        cell_point_counts: torch.Tensor,
        grid_size_x: int,
        grid_size_y: int,
    ) -> Tuple[npt.NDArray, int]:
        r"""
        Runs connected component analysis on the bird's-eye-view occupancy grid.

        Args:
            cell_point_counts: Number of stem points in each grid cell.
            grid_size_x: Number of grid cells along the x-axis.
            grid_size_y: Number of grid cells along the y-axis.

        Returns: Tuple consisting of the following elements:
            - :code:`label_grid`: Array containing the connected component label of each grid cell.
            - :code:`num_components`: Number of connected components found.

        Shape:
            - :code:`cell_point_counts`: :math:`(S_x \cdot S_y)`
            - Output:
                - :code:`label_grid`: :math:`(S_x, S_y)`

            | where
            |
            | :math:`S_x` = number of grid cells along the x-axis
            | :math:`S_y` = number of grid cells along the y-axis
        """
        stem_count_grid = cell_point_counts.reshape(grid_size_x, grid_size_y)
        occupancy_mask = (stem_count_grid > 0).cpu().numpy()

        dilation_radius = int(self.max_connection_distance / self.grid_size)

        if dilation_radius >= 1:
            dilation_structure_size = 2 * dilation_radius + 1
            occupancy_mask = scipy.ndimage.binary_dilation(
                occupancy_mask, structure=np.ones((dilation_structure_size, dilation_structure_size), dtype=bool)
            )

        label_grid, num_components = scipy.ndimage.label(occupancy_mask, structure=np.ones((3, 3), dtype=bool))

        return label_grid, num_components

    def _compute_component_queries(  # pylint: disable=too-many-locals, too-many-positional-arguments
        self,
        label_grid: np.ndarray,
        num_components: int,
        stem_xyz: torch.Tensor,
        stem_features: torch.Tensor,
        stem_cell_indices: torch.Tensor,
        stem_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes one instance query for each connected component in the bird's-eye-view grid.

        Args:
            label_grid: Array with component labels.
            num_components: Number of connected components.
            stem_xyz: xyz-coordinates of the stem points.
            stem_features: Feature vectors of the stem points.
            stem_cell_indices: Flattened cell indices for each stem point.
            stem_indices: Original indices of stem points within the current batch item.

        Returns: Tuple consisting of the following elements:
            - :code:`queries`: Query embeddings for all connected components.
            - :code:`selected_indices`: Indices of the stem points that were selected as representative query points.

        Shape:
            - :code:`label_grid`: :math:`(S_x, S_y)`
            - :code:`stem_xyz`: :math:`(N_{stem}, 3)`
            - :code:`stem_features`: :math:`(N_{stem}, D_{in})`
            - :code:`stem_cell_indices`: :math:`(N_{stem})`
            - :code:`stem_indices`: :math:`(N_{stem})`
            - Output:
                - :code:`queries`: :math:`(N_{comp}, D_{emb})`
                - :code:`selected_indices`: :math:`(N_{comp})`

            | where
            |
            | :math:`S_x` = number of grid cells along the x-axis
            | :math:`S_y` = number of grid cells along the y-axis
            | :math:`N_{stem}` = number of stem points
            | :math:`N_{comp}` = number of connected components
            | :math:`D_{in}` = number of input feature channels
            | :math:`D_{emb}` = number of query embedding channels
        """
        device = stem_xyz.device

        component_labels = torch.tensor(label_grid.flatten(), dtype=torch.long, device=device)[stem_cell_indices]

        valid_component_mask = component_labels > 0
        valid_xyz = stem_xyz[valid_component_mask]
        valid_features = stem_features[valid_component_mask]
        valid_indices = stem_indices[valid_component_mask]
        valid_component_ids = component_labels[valid_component_mask] - 1

        if len(valid_xyz) == 0:
            return (
                torch.empty((0, self.embedding_dim), dtype=stem_xyz.dtype, device=device),
                torch.empty((0,), dtype=torch.long, device=device),
            )

        centroids = scatter_mean(valid_xyz[:, :2], valid_component_ids, dim=0, dim_size=num_components)

        nearest_indices, _ = knn_search(
            valid_xyz[:, :2],
            centroids,
            torch.zeros(len(valid_xyz), dtype=torch.long, device=device),
            torch.zeros(num_components, dtype=torch.long, device=device),
            torch.tensor([len(valid_xyz)], dtype=torch.long, device=device),
            torch.tensor([num_components], dtype=torch.long, device=device),
            k=1,
            return_sorted=False,
        )
        selected_indices = valid_indices[nearest_indices.flatten()]

        query_inputs = []
        if self.use_stem_features:
            pooled_features = scatter(
                valid_features,
                valid_component_ids,
                dim=0,
                dim_size=num_components,
                reduce=self.feature_pooling_method,
            )
            projected_features = self.stem_projection(pooled_features)
            query_inputs.append(projected_features)
        if self.use_stem_positions:
            query_inputs.append(centroids)

        query_input = torch.cat(query_inputs, dim=1)

        queries = self.query_projection(query_input)

        return queries, selected_indices

    def forward(  # pylint: disable=too-many-locals, unused-argument, too-many-positional-arguments
        self,
        xyz: torch.Tensor,
        backbone_features: torch.Tensor,
        semantic_labels: torch.Tensor,
        batch_indices: torch.Tensor,  # Required for interface compatibility
        point_cloud_sizes: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Generates instance and semantic queries for each batch item.

        Args:
            xyz: xyz-coordinates of the input points/voxels.
            backbone_features: Features of the input points/voxels from the backbone network.
            semantic_labels: Semantic labels used to exclude ignored classes from instance query generation.
            batch_indices: Indices indicating to which input point cloud each point/voxel in the batch belongs.
            point_cloud_sizes: Number of points/voxels contained in each input point cloud.

        Returns: Tuple consisting of the following elements:
            - :code:`queries`: List of query embedding tensors, one per batch item. Each tensor contains the instance
              queries followed by the learned semantic queries.
            - :code:`selected_indices_list`: List of tensors containing the indices of the stem points that were
              selected as instance queries, one per batch item.

        Shape:
            - :code:`xyz`: :math:`(N, 3)`
            - :code:`backbone_features`: :math:`(N, D_{in})`
            - :code:`semantic_labels`: :math:`(N)`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - Output: Both outputs are lists of length :math:`B`.
              The i-th element of :code:`queries` has shape :math:`(Q_i + C, D_q)`.
              The i-th element of :code:`selected_indices_list` has shape :math:`(Q_i)`.

            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of input points/voxels
            | :math:`Q_i` = number of instance queries in the i-th batch item
            | :math:`C` = number of semantic classes
            | :math:`D_{in}` = number of input feature channels
            | :math:`D_q` = number of query embedding channels
        """
        device = backbone_features.device
        batch_size = len(point_cloud_sizes)

        queries: List[torch.Tensor] = []
        selected_indices_list: List[torch.Tensor] = []

        batch_boundaries = torch.cumsum(point_cloud_sizes, dim=0)

        stem_indices = torch.where(torch.isin(semantic_labels, cast(torch.Tensor, self.target_class_ids)))[0]
        stem_batch_indices = batch_indices[stem_indices]
        stem_xyz = xyz[stem_indices]
        stem_features = backbone_features[stem_indices]

        stem_point_cloud_sizes = torch.bincount(stem_batch_indices, minlength=batch_size)

        stem_cell_indices, cell_point_counts, grid_sizes_x, grid_sizes_y = self._compute_grid(
            stem_xyz, stem_batch_indices, stem_point_cloud_sizes
        )

        for batch_idx in range(batch_size):
            batch_mask = stem_batch_indices == batch_idx
            batch_stem_indices = stem_indices[batch_mask]
            batch_stem_xyz = stem_xyz[batch_mask]
            batch_stem_features = stem_features[batch_mask]

            if len(batch_stem_indices) == 0:
                queries.append(self.query_embedding.weight.clone())
                selected_indices_list.append(torch.empty((0,), dtype=torch.long, device=device))
                continue

            if batch_idx > 0:
                batch_stem_indices = batch_stem_indices - batch_boundaries[batch_idx - 1]

            label_grid, num_components = self._connected_component_analysis(
                cell_point_counts[batch_idx], int(grid_sizes_x[batch_idx].item()), int(grid_sizes_y[batch_idx].item())
            )

            if num_components == 0:
                queries.append(self.query_embedding.weight.clone())
                selected_indices_list.append(torch.empty((0,), dtype=torch.long, device=device))
                continue

            instance_queries, selected_indices = self._compute_component_queries(
                label_grid,
                num_components,
                batch_stem_xyz,
                batch_stem_features,
                stem_cell_indices[batch_idx],
                batch_stem_indices,
            )

            queries.append(torch.cat([instance_queries, self.query_embedding.weight], dim=0))
            selected_indices_list.append(selected_indices)

        return queries, selected_indices_list
