"""Crown-top-based query initializer for OneFormer3D."""

__all__ = ["CrownTopQueryInitializer"]

from typing import Dict, List, Optional, Tuple, TypeAlias, Union, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch_scatter import scatter_max
import scipy.ndimage as ndi
from skimage.morphology import disk
from skimage.feature import peak_local_max  # pylint: disable=no-name-in-module

from pointtorch_dev.models.blocks import PointMLP

FloatArray: TypeAlias = npt.NDArray[Union[np.float32, np.float64]]
LongArray: TypeAlias = npt.NDArray[np.int64]


class CrownTopQueryInitializer(nn.Module):
    """
    Query initializer based on crown-top detection.

    This initializer detects tree crown tops by constructing a 2D canopy height model and identifying local maxima.
    These maxima are used as reference points to generate instance queries. The detected crown-top points are projected
    into query embeddings via an MLP. Additionally, semantic queries are added as learnable embeddings.

    Args:
        input_channels: Number of input feature channels from the backbone.
        embedding_dim: Number of feature channels of the query embeddings to learn.
        num_classes: Number of semantic classes for which to generate queries.
        class_to_id: Mapping of class names to numeric class IDs as used the input semantic labels. Must be provided
            if :code:`target_classes` is not :code:`None`.
        target_classes:  Names of the semantic classes (referring to the input semantic labels) of classes whose
            points should be used for the query generation. If not specified, all points are considered
            for query generation.
        grid_size: 2D grid size used for the canopy height model. Defaults to :code:`0.2`.
        min_distance_crown_tops: Minimum horizontal distance between local maxima of the canopy height model
            for them to be considered separate crown tops. Defaults to :code:`2`.
        min_points_crown_detection: Minimum number of points required to consider a crown candidate during detection.
            Defaults to :code:`50`.
        min_tree_height: Minimum height a local maximum must have to be considered a crown top. Defaults to :code:`2.5`.
        smooth_canopy_height_model: Whether to smooth the canopy height model using a Gaussian blur filter. Defaults to
            :code:`True`.
        smooth_sigma: Standard deviation (:math:`\\sigma`) of the Gaussian blur filter used to smooth the canopy height
            model. Defaults to :code:`1`.
        include_crown_data_in_query: Whether the detected crown top positions should be included in the inputs of the
            MLP that generates the instance query embeddings.

    Raises:
        ValueError: If :code:`target_classes` is not :code:`None` but :code:`id_to_class` is :code:`None`.
    """

    def __init__(
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        *,
        class_to_id: Optional[Dict[str, int]] = None,
        target_classes: Optional[List[str]] = None,
        grid_size: float = 0.2,
        min_distance_crown_tops: float = 2,
        min_points_crown_detection: float = 50,
        min_tree_height: float = 2.5,
        smooth_canopy_height_model: bool = True,
        smooth_sigma: float = 1,
        include_crown_data_in_query: bool = True,
    ):
        super().__init__()

        self._grid_size = grid_size
        self._min_distance_crown_tops = min_distance_crown_tops
        self._min_points_crown_detection = min_points_crown_detection
        self._min_tree_height = min_tree_height
        self._smooth_canopy_height_model = smooth_canopy_height_model
        self._smooth_sigma = smooth_sigma

        self._target_class_ids: Optional[npt.NDArray]
        if target_classes is not None:
            if class_to_id is None:
                raise ValueError("class_to_id must be provided if target_classes is set.")
            self._target_class_ids = np.array([class_to_id[class_name] for class_name in target_classes])
        else:
            self._target_class_ids = None

        self._include_crown_data_in_query = include_crown_data_in_query

        query_projection_input_channels = input_channels
        if include_crown_data_in_query:
            query_projection_input_channels += 3

        self.query_projection = PointMLP(
            [query_projection_input_channels, embedding_dim, embedding_dim],
            activation_fn=nn.ReLU,
            bias=True,
            last_layer_bias=True,
            last_layer_with_activation=False,
        )
        self.query_embedding = nn.Embedding(num_classes, embedding_dim)

    @staticmethod
    def create_height_map(  # pylint: disable=too-many-locals
        xyz: FloatArray,
        grid_size: float,
    ) -> Tuple[FloatArray, LongArray, FloatArray, LongArray]:
        r"""
        Creates a 2D height map from a given point cloud. For this purpose, the 3D point cloud is projected onto a 2D
        grid and the maximum z-coordinate within each grid cell is recorded. The value of grid cells that do not contain
        any point is set to zero. Before creating the height map, the point cloud is normalized by subtracting the
        minimum z-coordinate.

        Args:
            xyz: Coordinates of each point.
            grid_size: Grid size of the height map.

        Returns:
            :A tuple with the following elements:
                - :code:`height_map`: Canopy height map.
                - :code:`point_counts`: A map of the same size as :code:`height_map` containing the number of points
                  within each grid cell.
                - :code:`grid_origin`: 2D position of the grid origin.
                - :code:`index_map`: A map containing the index of the point chosen as maximum for each grid cell.
                  Indices for cells that do not contain points are set to -1.

        Shape:
            - :code:`xyz`: :math:`(N, 3)`
            - Output:
                - :code:`height_map`: :math:`(W, H)`
                - :code:`point_counts`: :math:`(W, H)`,
                - :code:`grid_origin`: :math:`(2)`
                - :code:`index_map`: :math:`(W, H)`.

            | where
            |
            | :math:`N` = number of points
            | :math:`W` = extent of the height map in x-direction
            | :math:`H` = extent of the height map in y-direction
        """

        if len(xyz) == 0:
            return (
                np.empty((0, 0), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
                np.empty((2), dtype=np.float64),
                np.empty((0, 0), dtype=np.int64),
            )

        bounding_box = np.vstack([xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)])

        xyz = xyz.copy()
        xyz[:, :2] = xyz[:, :2] - bounding_box[0]
        xyz[:, 2] = xyz[:, 2] - xyz[:, 2].min(axis=0)

        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        xyz_torch = torch.from_numpy(xyz).to(device)
        grid_indices = torch.floor(xyz_torch[:, :2] / grid_size).long()
        first_cell = np.floor(bounding_box[0] / grid_size).astype(np.int64)
        last_cell = np.floor(bounding_box[1] / grid_size).astype(np.int64)

        num_cells = last_cell - first_cell + 1

        unique_grid_indices, inverse_indices, point_counts_per_grid_cell = torch.unique(
            grid_indices, sorted=True, return_counts=True, return_inverse=True, dim=0
        )
        del grid_indices

        max_height, max_height_indices = scatter_max(xyz_torch[:, 2], inverse_indices, dim=0)

        unique_grid_indices_np = unique_grid_indices.cpu().numpy()
        del unique_grid_indices

        height_map = np.zeros(num_cells)
        height_map[unique_grid_indices_np[:, 0], unique_grid_indices_np[:, 1]] = max_height.cpu().numpy()
        point_counts = np.zeros(num_cells, dtype=np.int64)
        point_counts[unique_grid_indices_np[:, 0], unique_grid_indices_np[:, 1]] = (
            point_counts_per_grid_cell.cpu().numpy()
        )
        index_map = np.full(num_cells, fill_value=-1, dtype=np.int64)
        index_map[unique_grid_indices_np[:, 0], unique_grid_indices_np[:, 1]] = max_height_indices.cpu().numpy()

        return height_map, point_counts, first_cell * grid_size, index_map

    def compute_crown_top_positions(  # pylint: disable=too-many-locals
        self, xyz: FloatArray, semantic_segmentation: Optional[LongArray]
    ) -> Tuple[FloatArray, LongArray, FloatArray, FloatArray, LongArray]:
        r"""
        Constructs a 2D canopy height model, identifies the local maxima corresponding to the crown tops and calculates
        their 2D position.

        Args:
            xyz: xyz-coordinates of all points.
            semantic_segmentation: Class IDs of each point.

        Returns:
            :A tuple with the following elements:
                - :code:`crown_top_positions`: 2D position of each crown top as floating point coordinates.
                - :code:`crown_top_positions_grid`: Tree positions as integer coordinates in the grid coordinate system
                  of the canopy height model.
                - :code:`canopy_height_model`: Canopy height model
                - :code:`grid_origin`: 2D position of the grid origin of the canopy height model.
                - :code:`crown_top_indices`: Index of each point chosen as crown.

        Shape:
            - :code:`xyz`: :math:`(N, 3)`
            - :code:`semantic_segmentation`: :math:`(N)`
            - Output:
                - :code:`crown_top_positions`: :math:`(C, 2)`,
                - :code:`crown_top_positions_grid`: :math:`(C, 2)`,
                - :code:`canopy_height_model`: :math:`(W, H)`
                - :code:`grid_origin`: :math:`(2)`,
                - :code:`crown_top_indices`: :math:`(C)`.

            | where
            |
            | :math:`N` = number of points
            | :math:`C` = number of crown instances
            | :math:`W` = extent of the canopy height model in x-direction
            | :math:`H` = extent of the canopy height model in y-direction

        Raises:
            ValueError: If :code:`semantic_segmentation` is :code:`None` and :code:`target_classes` (constructor
                argument) is not :code:`None`.
        """
        original_indices = np.arange(len(xyz), dtype=np.int64)
        if self._target_class_ids is not None:
            if semantic_segmentation is not None:
                target_mask = np.isin(semantic_segmentation, self._target_class_ids)
                xyz = xyz[target_mask]
                original_indices = original_indices[target_mask]
            else:
                raise ValueError("Semantic segmentation labels must be provided if target class IDs are specified.")

        if len(xyz) == 0:
            return (
                np.empty((0, 2), dtype=np.float64),
                np.empty((0, 2), dtype=np.int64),
                np.empty((0, 0), dtype=np.float64),
                np.empty((2,), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
            )

        canopy_height_model, count_map, grid_origin, indices_map = self.create_height_map(
            xyz, grid_size=self._grid_size
        )

        if self._smooth_canopy_height_model:
            smoothed_canopy_height_model = cast(
                FloatArray, ndi.gaussian_filter(canopy_height_model, sigma=self._smooth_sigma)
            )
            weights = ndi.gaussian_filter((canopy_height_model > 0).astype(float), sigma=self._smooth_sigma)
            weights[weights == 0] = 1
            smoothed_canopy_height_model /= weights.astype(smoothed_canopy_height_model.dtype)
            smoothed_canopy_height_model[canopy_height_model == 0] = 0
            canopy_height_model = smoothed_canopy_height_model

        filtered_canopy_height_model = canopy_height_model.copy()
        filtered_canopy_height_model[count_map < self._min_points_crown_detection] = 0

        min_distance = int(self._min_distance_crown_tops / self._grid_size)
        footprint = disk(min_distance)

        crown_top_positions_grid = peak_local_max(
            filtered_canopy_height_model,
            exclude_border=False,
            min_distance=min_distance,
            threshold_abs=self._min_tree_height,
            footprint=footprint,
        )

        crown_top_indices = indices_map[crown_top_positions_grid[:, 0], crown_top_positions_grid[:, 1]]
        crown_top_indices = original_indices[crown_top_indices]

        # map grid coordinates to point coordinates
        crown_top_positions = crown_top_positions_grid.astype(np.float64)
        crown_top_positions = crown_top_positions * self._grid_size + grid_origin

        return crown_top_positions, crown_top_positions_grid, canopy_height_model, grid_origin, crown_top_indices

    def forward(  # pylint: disable=too-many-locals, too-many-positional-arguments
        self,
        backbone_features: torch.Tensor,
        input_xyz: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        semantic_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Generate queries using crown top detection.

        Args:
            backbone_features: Features of the input points.
            input_xyz: xyz-coordinates of the input points.
            batch_indices: Indices indicating to which input point cloud each point/voxel in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            semantic_labels: Semantic labels to be used to exclude certain classes from the query generation. Required
                if :code:`target_classes` (constructor argument) is set.

        Returns: A tuple with the following elements:
            - :code:`queries`: Query embedding vectors. The last :code:`num_classes` queries are semantic queries.
            - :code:`selected_indices_list`: Indices of selected points for instance queries.

        Shape:
            - :code:`backbone_features`: :math:`(N, D_{in})`
            - :code:`input_xyz`: :math:`(N, 3)`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`semantic_labels`: :math:`(N)`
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
            | :math:`D_q` = number of query embedding channels
        """
        device = backbone_features.device
        batch_size = len(point_cloud_sizes)

        queries: List[torch.Tensor] = []
        selected_indices_list: List[torch.Tensor] = []

        for batch_idx in range(batch_size):
            batch_item_mask = batch_indices == batch_idx
            batch_xyz = input_xyz[batch_item_mask]
            batch_backbone_features = backbone_features[batch_item_mask]

            batch_semantic_labels: Optional[npt.NDArray]
            if semantic_labels is not None:
                batch_semantic_labels = semantic_labels[batch_item_mask].cpu().numpy()
            else:
                batch_semantic_labels = None

            _, _, _, _, crown_top_indices = self.compute_crown_top_positions(
                batch_xyz.cpu().numpy(), batch_semantic_labels
            )

            if len(crown_top_indices) == 0:
                queries.append(self.query_embedding.weight)
                selected_indices_list.append(torch.tensor([], dtype=torch.long, device=device))
                continue

            selected_indices = torch.from_numpy(crown_top_indices).long().to(device)

            query_input = batch_backbone_features[selected_indices]

            # Create instance query embeddings from voxel features, stem positions, and diameters
            if self._include_crown_data_in_query:
                query_input = torch.cat(
                    [
                        batch_backbone_features[selected_indices],
                        batch_xyz[selected_indices],
                    ],
                    dim=-1,
                )

            instance_queries = self.query_projection(query_input)

            # Combine with semantic queries
            queries.append(torch.cat((instance_queries, self.query_embedding.weight), dim=0))
            selected_indices_list.append(selected_indices)

        return queries, selected_indices_list
