# pylint: disable=protected-access
"""TreeX-based query initializer for OneFormer3D."""

__all__ = ["TreeXQueryInitializer"]

from dataclasses import asdict
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import numpy as np
import numpy.typing as npt
from pointtree.instance_segmentation import TreeXAlgorithm, tree_x_presets
from pointtree.operations import (
    cloth_simulation_filtering,
    create_digital_terrain_model,
    distance_to_dtm,
)
import torch
from torch import nn
from torch_cluster import knn


class TreeXQueryInitializer(nn.Module):
    """
    Query initializer based on the treeX algorithm from the pointtree package, which is described in `Burmeister, \
    Josafat-Mattias, et al. "treeX: Unsupervised Tree Instance Segmentation in Dense Forest Point Clouds." arXiv \
    preprint arXiv:2509.03633 (2025). <https://doi.org/10.48550/arXiv.2509.03633>`__
    
    Uses the treeX stem detection to identify tree stem positions and diameters, then projects these features through an
    MLP to create query embeddings. Each detected stem becomes an instance query, and semantic queries are added as
    learnable embeddings.

    Args:
        input_channels: Number of input feature channels from the backbone.
        embedding_dim: Number of feature channels for query embeddings.
        num_classes: Number of semantic classes for which to generate queries.
        class_to_id: Mapping of class names to numeric class IDs as used in the input semantic labels. Must be
            provided if :code:`target_classes` is not :code:`None`.
        target_classes: Names of the semantic classes whose points should be used for treeX stem detection. If not
            specified, all input points are considered.
        terrain_classes: Names of the semantic classes (referring to the input semantic labels) of classes whose
            points should be used for constructing the terrain model used by the treeX algorithm. If not specified, the
            cloth simulation filtering algorithm is used to detect terrain points.
        tree_x_preset: Name of a treeX preset configuration to use: :code:`"original"` | :code:`"tls"` | :code:`"uls"`.
            If provided, preset parameters will be used as defaults.
        include_stem_data_in_query: Whether the detected stem positions and diameters should be included in the inputs
            of the MLP that generates the instance query embeddings.
        **tree_x_config: Additional treeX configuration parameters that override preset defaults.

    Raises:
        ValueError: If :code:`target_classes` or :code:`terrain_classes` are not :code:`None` but :code:`id_to_class` is
            :code:`None`.
    """

    def __init__(
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        *,
        class_to_id: Optional[Dict[str, int]] = None,
        target_classes: Optional[List[str]] = None,
        terrain_classes: Optional[List[str]] = None,
        tree_x_preset: Optional[Literal["original", "tls", "uls"]] = None,
        include_stem_data_in_query: bool = True,
        **tree_x_config,
    ):
        super().__init__()

        self.target_class_ids: Optional[torch.Tensor]
        if target_classes is not None:
            if class_to_id is None:
                raise ValueError("class_to_id must be provided if target_classes is set.")

            target_class_ids = [class_to_id[class_name] for class_name in target_classes]
            self.register_buffer("target_class_ids", torch.tensor(target_class_ids, dtype=torch.long))
        else:
            self.target_class_ids = None

        self.terrain_class_ids: Optional[torch.Tensor]
        if terrain_classes is not None:
            if class_to_id is None:
                raise ValueError("class_to_id must be provided if terrain_classes is set.")

            terrain_class_ids = [class_to_id[class_name] for class_name in terrain_classes]
            self.register_buffer("terrain_class_ids", torch.tensor(terrain_class_ids, dtype=torch.long))
        else:
            self.terrain_class_ids = None

        resolved_tree_x_config = self._build_tree_x_config(tree_x_preset, tree_x_config)
        self.tree_x = TreeXAlgorithm(**resolved_tree_x_config)

        self._include_stem_data_in_query = include_stem_data_in_query
        query_projection_input_channels = input_channels
        if include_stem_data_in_query:
            # backbone features + stem position + DBH are used as input
            query_projection_input_channels += 4

        self.query_projection = nn.Sequential(
            nn.Linear(query_projection_input_channels, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.query_embedding = nn.Embedding(num_classes, embedding_dim)

    def _run_tree_x_stem_detection(
        self, xyz: npt.NDArray, terrain_xyz: Optional[npt.NDArray]
    ) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """
        Run TreeX algorithm up to stem detection.

        Args:
            xyz: Point coordinates of points among which to detect tree stems.
            terrain_xyz: Point coordinates of terrain points. If not provided, the cloth simulation filtering algorithm
                is used to detect terrain points in :code:`xyz`.

        Returns: Tuple with the following elements:
            - :code:`stem_positions_xy`: xy-coordinates of detected stem positions at breast height.
            - :code:`stem_diameters`: Diameters of the detected stems at breast height.
            - :code:`terrain_heights_at_stems`: Ground heights at the detected stem positions.

        Shape:
            - :code:`xyz`: :math:`(N, 3)`
            - :code:`terrain_xyz`: :math:`(N', 3)`
            - Output:
                - :code:`stem_positions_xy`: :math:`(T, 2)`
                - :code:`stem_diameters`: :math:`(T, )`
                - :code:`terrain_heights_at_stems`: :math:`(T, )`

            | where
            |
            | :math:`N` = number of target points
            | :math:`N'` = number of terrain points
            | :math:`T` = number of detected stems
        """
        if len(xyz) == 0:
            return (
                np.empty((0, 2), dtype=xyz.dtype),
                np.empty((0,), dtype=xyz.dtype),
                np.empty((0,), dtype=xyz.dtype),
            )

        if terrain_xyz is None:
            terrain_classification = cloth_simulation_filtering(
                xyz,
                classification_threshold=self.tree_x._csf_terrain_classification_threshold,
                resolution=self.tree_x._csf_resolution,
                rigidness=self.tree_x._csf_rigidness,
                correct_steep_slope=self.tree_x._csf_correct_steep_slope,
                iterations=self.tree_x._csf_iterations,
            )

            terrain_xyz = xyz[terrain_classification == 0]

        if len(terrain_xyz) > 0:
            dtm, dtm_offset = create_digital_terrain_model(
                terrain_xyz,
                grid_resolution=self.tree_x._dtm_resolution,
                k=self.tree_x._dtm_k,
                p=self.tree_x._dtm_power,
                voxel_size=self.tree_x._dtm_voxel_size,
            )

            dists_to_dtm = distance_to_dtm(xyz, dtm, dtm_offset, self.tree_x._dtm_resolution)
        else:
            # if no terrain points are found, we assume a constant terrain height at min_z
            min_z = xyz[:, 2].min()
            dtm_offset = xyz[:, :2].min(axis=0)
            dists_to_dtm = xyz[:, 2] - xyz[:, 2].min()
            num_dtm_cells = (
                np.floor((xyz[:, :2].max(axis=0) - dtm_offset) / self.tree_x._dtm_resolution).astype(np.int64) + 1
            )
            dtm = np.full(tuple(num_dtm_cells), fill_value=min_z, dtype=xyz.dtype)

        # Extract stem layer
        stem_layer_filter = np.flatnonzero(
            np.logical_and(
                dists_to_dtm >= self.tree_x._stem_search_min_z,
                dists_to_dtm < self.tree_x._stem_search_max_z,
            )
        )
        stem_layer_xyz = xyz[stem_layer_filter]
        del stem_layer_filter

        if len(stem_layer_xyz) == 0:
            return (
                np.empty((0, 2), dtype=xyz.dtype),
                np.empty((0,), dtype=xyz.dtype),
                np.empty((0,), dtype=xyz.dtype),
            )

        stem_positions_xy, stem_diameters, _ = self.tree_x.detect_stems(stem_layer_xyz, dtm, dtm_offset)

        # Get terrain heights at stem positions
        if len(stem_positions_xy) == 0:
            terrain_heights_at_stems = np.empty((0,), dtype=xyz.dtype)
        else:
            terrain_heights_at_stems = self._interpolate_dtm_at_positions(
                stem_positions_xy, dtm, dtm_offset, self.tree_x._dtm_resolution
            )

        return stem_positions_xy, stem_diameters, terrain_heights_at_stems

    @staticmethod
    def _interpolate_dtm_at_positions(  # pylint: disable=too-many-locals
        positions_xy: np.ndarray,
        dtm: np.ndarray,
        dtm_offset: np.ndarray,
        dtm_resolution: float,
    ) -> np.ndarray:
        """
        Interpolate terrain heights at given XY positions using bilinear interpolation.

        Args:
            positions_xy: xy-coordinates of the points for which to interpolate the terrain heights.
            dtm: Digital terrain model.
            dtm_offset: xy-coordinates of DTM origin.
            dtm_resolution: DTM grid resolution.

        Returns: Array of interpolated heights.
        """

        xyz = np.column_stack((positions_xy, np.zeros(len(positions_xy), dtype=positions_xy.dtype)))

        dists_to_dtm = distance_to_dtm(xyz, dtm, dtm_offset, dtm_resolution)

        # if a point has a negative distance to the DTM, then the terrain height at this point is positive
        # because the z-coordinates of all input points were set to zero
        terrain_heights = -1 * dists_to_dtm

        return terrain_heights

    @staticmethod
    def _match_stems_to_voxels(
        stem_xyz: torch.Tensor,
        voxel_xyz: torch.Tensor,
    ) -> torch.Tensor:
        """
        Match stem positions to nearest voxels in the downsampled point cloud.

        Args:
            stem_xyz: xyz-coordinates of detected stem positions.
            voxel_xyz: xyz-coordinates of voxel centers.

        Returns: Indices of the voxels closest to each stem position.
        """
        if len(voxel_xyz) == 0 or len(stem_xyz) == 0:
            return torch.full((len(stem_xyz),), -1, dtype=torch.long, device=stem_xyz.device)

        edge_index = knn(voxel_xyz, stem_xyz.to(voxel_xyz.dtype), k=1)
        nearest_voxel_indices = edge_index[1]

        return nearest_voxel_indices

    def forward(  # pylint: disable=too-many-locals, too-many-positional-arguments
        self,
        backbone_features: torch.Tensor,
        input_xyz: torch.Tensor,
        downsampled_xyz: torch.Tensor,
        input_point_cloud_sizes: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        semantic_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Generate queries using treeX stem detection.

        Args:
            backbone_features: Features of the input points/voxels.
            input_xyz: Original input point xyz-coordinates for treeX stem detection.
            downsampled_xyz: Voxel center coordinates after downsampling.
            input_point_cloud_sizes: Number of points contained in each input point cloud (full resolution).
            point_cloud_sizes: Number of points/voxels contained in each input point cloud (downsampled).
            semantic_labels: Semantic labels for the full-resolution input points. Required if :code:`target_classes`
                (constructor argument) is set.

        Returns: Tuple consisting of the following elements:
            - :code:`queries`: Query embedding vectors. The last :code:`num_classes` queries are semantic queries.
            - :code:`selected_indices_list`: Indices of the points/voxels that were selected as instance queries.

        Shape:
            - :code:`backbone_features`: :math:`(N', D_{in})`
            - :code:`input_xyz`: :math:`(N, 3)`
            - :code:`downsampled_xyz`: :math:`(N', 3)`
            - :code:`input_point_cloud_sizes`: :math:`(B)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`semantic_labels`: :math:`(N)`
            - Output:
                - :code:`queries`: List of length :math:`B` where each element has shape :math:`(Q_i + C, D_q)`,
                - :code:`selected_indices_list`: List of length :math:`B` where each element has shape :math:`(Q_i)`

            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of points before downsampling
            | :math:`N'` = number of points after downsampling
            | :math:`Q_i` = number of instance queries in the i-th batch item
            | :math:`C` = number of semantic classes
            | :math:`D_{in}` = number of input feature channels
            | :math:`D_{emb}` = number of instance embedding channels
            | :math:`D_q` = number of query embedding channels

        Raises:
            ValueError: If :code:`semantic_labels` is :code:`None` but :code:`target_classes` or :code:`terrain_classes`
                (constructor arguments) are not :code:`None`.
        """
        device = backbone_features.device
        batch_size = len(point_cloud_sizes)

        queries: List[torch.Tensor] = []

        input_xyz_list = list(torch.split(input_xyz, input_point_cloud_sizes.tolist()))
        downsampled_xyz_list = list(torch.split(downsampled_xyz, point_cloud_sizes.tolist()))
        backbone_features_list = list(torch.split(backbone_features, point_cloud_sizes.tolist()))
        if self.target_class_ids is not None or self.terrain_class_ids is not None:
            if semantic_labels is None:
                raise ValueError(
                    "Semantic segmentation labels must be provided if target or terrain class IDs are" + "specified."
                )
            semantic_labels_list: Optional[List[torch.Tensor]] = list(
                torch.split(semantic_labels, input_point_cloud_sizes.tolist())
            )
        else:
            semantic_labels_list = None

        selected_indices_list: List[torch.Tensor] = []
        for batch_idx in range(batch_size):
            batch_xyz = input_xyz_list[batch_idx]
            batch_voxel_xyz = downsampled_xyz_list[batch_idx]
            batch_voxel_features = backbone_features_list[batch_idx]

            target_xyz = batch_xyz
            terrain_xyz = None
            if self.target_class_ids is not None:
                target_xyz = batch_xyz[
                    torch.isin(cast(List[torch.Tensor], semantic_labels_list)[batch_idx], self.target_class_ids)
                ]
            if self.terrain_class_ids is not None:
                terrain_xyz = (
                    batch_xyz[
                        torch.isin(cast(List[torch.Tensor], semantic_labels_list)[batch_idx], self.terrain_class_ids)
                    ]
                    .cpu()
                    .numpy()
                )

            with torch.no_grad():
                stem_positions_xy, stem_diameters, terrain_heights_at_stems = self._run_tree_x_stem_detection(
                    target_xyz.cpu().numpy(), terrain_xyz=terrain_xyz
                )

            # If no stems detected, use only semantic queries
            if len(stem_positions_xy) == 0:
                queries.append(self.query_embedding.weight)
                selected_indices_list.append(torch.tensor([], dtype=torch.long, device=device))
                continue

            # Compute stem positions 1.3 m above ground
            stem_z = terrain_heights_at_stems + 1.3
            stem_xyz = np.column_stack([stem_positions_xy, stem_z])
            stem_xyz_torch = torch.from_numpy(stem_xyz).float().to(device)
            stem_diameters_torch = torch.from_numpy(stem_diameters).float().to(device)

            selected_indices = self._match_stems_to_voxels(stem_xyz_torch, batch_voxel_xyz)

            if len(selected_indices) == 0:
                queries.append(self.query_embedding.weight)
                selected_indices_list.append(torch.tensor([], dtype=torch.long, device=device))
                continue

            query_input = batch_voxel_features[selected_indices]

            # Create instance query embeddings from voxel features, stem positions, and diameters
            if self._include_stem_data_in_query:
                query_input = torch.cat(
                    [
                        query_input,
                        stem_xyz_torch,
                        stem_diameters_torch.unsqueeze(-1),
                    ],
                    dim=-1,
                )
            instance_queries = self.query_projection(query_input)

            queries.append(torch.cat((instance_queries, self.query_embedding.weight), dim=0))

            # Store voxel indices (relative to this batch item)
            selected_indices_list.append(selected_indices)

        return queries, selected_indices_list

    @staticmethod
    def _build_tree_x_config(
        tree_x_preset: Optional[Literal["original", "tls", "uls"]],
        tree_x_config: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Merges preset defaults with explicit treeX settings.

        Args:
            tree_x_preset: Name of a treeX preset configuration to use: :code:`"original"` | :code:`"tls"` |
                :code:`"uls"`.
            tree_x_config: Dictionary of treeX configuration parameters which are used to overwrite the defaults from
                the preset if they are not :code:`None`.

        Returns: Merged treeX configuration dictionary.

        Raises:
            ValueError: If :code:`tree_x_preset` is set to an unknown preset name.
        """
        config = {}

        if tree_x_preset is not None:
            available_presets = getattr(tree_x_presets, "__all__", [])
            tree_x_preset_class_name = (
                f"TreeXPreset{tree_x_preset.title() if tree_x_preset == 'original' else tree_x_preset.upper()}"
            )
            if tree_x_preset_class_name not in available_presets:
                available_str = ", ".join(sorted(available_presets))
                raise ValueError(
                    f"Unknown TreeX preset '{tree_x_preset_class_name}'. Available presets: {available_str}."
                )

            preset_cls = getattr(tree_x_presets, tree_x_preset_class_name)
            config = asdict(preset_cls())

        # Override with explicit config
        if tree_x_config is not None:
            config.update({key: value for key, value in tree_x_config.items() if value is not None})

        return config
