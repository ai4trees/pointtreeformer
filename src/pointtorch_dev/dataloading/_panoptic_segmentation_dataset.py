"""PyTorch dataset for panoptic segmentation tasks."""  # pylint: disable=too-many-lines

__all__ = ["PanopticSegmentationDataset"]

import hashlib
import math
from pathlib import Path
import sys
from typing import Callable, cast, Dict, List, Literal, Optional, Tuple, Union

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm

from pointtorch import PointCloud
from pointtorch_dev.operations.numpy import circles_intersect_rectangles, tile_point_cloud
from pointtorch_dev.transforms import RandomRotate, TreeMixer


class PanopticSegmentationDataset(Dataset):  # pylint: disable=too-many-instance-attributes
    r"""
    PyTorch dataset for panoptic segmentation tasks. The dataset divides a given point cloud into tiles whose width is
    :code:`tile_width` in x- and y-direction and whose extent in z-direction is not limited. An additional buffer region
    of width :code:`buffer_width` is added in x- and y-direction. A central region within each tile can be defined using
    :code:`center_width` (≤ :code:`tile_width`). This central region can be used when stitching of overlapping tiles
    in order to avoid duplications or boundary artifacts.

    Depending on the specified segmentation task, ground truth labels for semantic segmentation, instance segmentation,
    or both can be returned by the dataset. If instance IDs are present in the point cloud, they are expected to form a
    consecutive range starting from `0`.

    Args:
        point_cloud: The point cloud which the dataset should represent.
        dataset_id: ID of the point cloud which the dataset should represent.
        task: Task for which the dataset is to be used: :code:`"panoptic_segmentation"` |
            :code:`"semantic_segmentation"` | :code:`"instance_segmentation"`.
        tile_width: Width of the tiles to be output by the dataset.
        buffer_width: Width of the buffer region to add to each tile.
        stage: Which stage of the model pipeline this dataset is to be used for: :code:`"train"` | :code:`"val"` |
            :code:`"test"` | :code:`"predict"`. For all stages other than :code:`"predict"`, every point cloud must
            contain ground truth labels depending on :code:`task`. Data shuffling and data augmentation is applied if
            :code:`stage` == :code:`"train"`.
        cache_dir: Path of a directory to be used for caching internal files.
        center_width: Width of the center region within each tile. Must be a positive number in range
            :code:`(0, tile_width]`. If not specified, no dedicated center region is created. Defaults to :code:`None`.
        columns: Names of the point cloud columns to be provided in the `"points"` entries of the tiles. Defaults to
            :code:`None`, which means that only the xyz-coordinates are provided.
        extra_columns: Names of point cloud columns to be provided as separate entries in the tiles. This should be used
            for features that are not used as model input. Defaults to :code:`None`.
        generator: Numpy random generator to be used for data shuffling. Defaults to :code:`None`, which means that the
            default numpy random generator is used.
        get_instance_center: Callable that computes an instance center from a set of points of a given instance. The
            instance centers are used to compute the offset vectors to be predicted by a deep learning model.
        in_memory: Whether the internal point cloud tiles should be loaded into memory immediately in addition to being
            written to disk. If :code:`False`, can afterwards still be loaded into memory via the :code:`load_tiles`
            method. Defaults to :code:`False`.
        instance_segmentation_target_column: Name of the point cloud column containing the ground truth instance IDs for
            instance segmentation. Defaults to `"instance_id"`.
        invalid_instance_id: ID assigned to points not belonging to any instance. Must be smaller than all valid
            instance IDs and the valid instance IDs must be consecutive starting with :code:`invalid_instance_id + 1`.
        unlabeled_instance_id: ID assigned to points without instance labels. Must be smaller than
            :code:`invalid_instance_id` These points are ignored for instance target preprocessing. Defaults to
            :code:`None`.
        mask_column: Name of a point cloud column to be used as a mask for selecting the model input points. If
            specified, the column must contain a boolean mask. Defaults to :code:`None`, which means that no point
            masking is applied.
        max_points_per_tile: Maximum number of points that should be contained in a tile. If a tile contains more
            points, `max_points_per_tile` points are randomly sampled from it. Defaults to `None`, which means that all
            points are kept.
        min_instance_proportion_per_tile: How many points of an instance, measured relatively via the proportion, need
            to be included in an internal point cloud tile in order to mark the tile as "relevant" for the respective
            instance. Only the points of relevant tiles are considered for computing instance-related data such as
            their origin and shape and when loading the instances. Defaults to :code:`None`, which means that a single
            point of an instance effectively is sufficient to mark the tile as relevant for that instance. Only in this
            case it is guaranteed that the instance data and returned instances are identical to when all points of an
            instance are considered. If no tile has been marked relevant for an existing instance, all tiles
            containing points of that instance are used instead.
        overwrite_cache: Whether cached files should be ignored and overwritten. Defaults to :code:`False`.
        return_instance_offsets: Whether the dataset should provide offset vectors towards the instance center for each
            point. Defaults to :code:`False`.
        return_instance_size_ratios: Whether the dataset should provide for each target instance the ratio between the
            number of its points in the current point cloud tile and its total number of points. Defaults to
            :code:`False`.
        return_not_selected_points: Whether points not selected as model input should be included in the tiles. Defaults
            to :code:`None`, which means that points not selected as input are included in the tiles only when
            :code:`stage` is not :code:`"train"`.
        return_overlap_mask: Whether a boolean mask should returned that indicates which points of a tile lie in regions
            that overlap with neighboring tiles. Defaults to :code:`None`, which means that the boolean mask is returned
            when :code:`stage` is not :code:`"train"`.
        semantic_segmentation_target_column: Name of the point cloud column containing the ground truth class IDs for
            semantic segmentation. Defaults to `"classification"`.
        transforms: List of callables each applying a transformation to a given point cloud tile. Defaults to
            :code:`None`, which means that no transformations are applied.
        tree_mixer: If specified, a :code:`TreeMixer` object used for data augmentation by probabilistically switching
            tree instances from across the instances of other :code:`PanopticSegmentationDataset` objects. Defaults to
            :code:`None`, which means that this data augmentation is not applied.

    Raises:
        ValueError:
            | If :code:`center_width` is not in the range :code:`(0, tile_width]`
            | If :code:`mask_column` is specified, but not present in :code:`point_cloud`.
            | If :code:`min_instance_proportion_per_tile` is specified, but not in the range (0, 1].
            | If :code:`train` is :code:`True`, but the necessary labels are not present in :code:`point_cloud`
              (:code:`instance_segmentation_target_column`, :code:`semantic_segmentation_target_column`) depending on
              :code:`task` and :code:`stage`.
            | If instance IDs are present in the point cloud, but the valid ones do not form a consecutive range
              starting from 0 (only checked if :code:`stage` != :code:`"predict"`).

    Attributes:
        dataset_id: Unique identifier of the dataset, which equals the point cloud's identifier, if specified, or else
            the hash computed from several relevant attributes of the point cloud and dataset.
        tree_mixer: :code:`TreeMixer` object used for data augmentation or :code:`None`.
        tile_origin: Minimum coordinates of the tiled point cloud represented by the dataset.

    Shape:
        - :code:`tile_origin`: :math:`(D)`

        | where
        |
        | :math:`D` = number of coordinate dimensions
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals, too-many-positional-arguments, too-many-statements
        self,
        point_cloud: PointCloud,
        dataset_id: str,
        task: Literal[
            "panoptic_segmentation", "semantic_segmentation", "instance_segmentation", "unsupervised_pretraining"
        ],
        tile_width: float,
        buffer_width: float,
        stage: Literal["train", "val", "test", "predict"],
        cache_dir: Union[str, Path],
        *,
        center_width: Optional[float] = None,
        columns: Optional[List[str]] = None,
        extra_columns: Optional[List[str]] = None,
        generator: Optional[np.random.Generator] = None,
        get_instance_center: Optional[Callable[[PointCloud], npt.NDArray]] = None,
        in_memory: bool = False,
        instance_segmentation_target_column: str = "instance_id",
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        mask_column: Optional[str] = None,
        max_points_per_tile: Optional[int] = None,
        min_instance_proportion_per_tile: Optional[float] = None,
        overwrite_cache: bool = False,
        return_instance_offsets: bool = False,
        return_instance_size_ratios: bool = False,
        return_not_selected_points: Optional[bool] = None,
        return_overlap_mask: Optional[bool] = None,
        semantic_segmentation_target_column: str = "classification",
        transforms: Optional[List[Callable]] = None,
        tree_mixer: Optional[TreeMixer] = None,
    ):
        # maximum size of the HDF5 chunks in the tile cache file
        self._max_chunk_bytes = 4 * 1024 * 1024

        if center_width is not None and (center_width <= 0 or center_width > tile_width):
            raise ValueError(f"center_width must be in range (0, tile_width], but was set to {center_width}.")

        self._task = task
        self._query_radius = tile_width / 2
        self._buffer_width = buffer_width
        self._center_radius = center_width / 2 if center_width is not None else None
        self._stage = stage
        self._max_points_per_tile = max_points_per_tile
        self._return_instance_offsets = return_instance_offsets
        self._return_instance_size_ratios = return_instance_size_ratios
        self._return_overlap_mask = return_overlap_mask if return_overlap_mask is not None else stage != "train"

        self._mask_column = mask_column
        self._instance_segmentation_target_column = instance_segmentation_target_column

        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._start_instance_id = invalid_instance_id + 1

        self._get_instance_center = get_instance_center
        if return_not_selected_points is not None:
            self._return_not_selected_points = return_not_selected_points
        else:
            self._return_not_selected_points = stage != "train"
        self._semantic_segmentation_target_column = semantic_segmentation_target_column

        self._check_columns(
            point_cloud, semantic_segmentation_target_column, instance_segmentation_target_column, mask_column
        )

        self._transforms = transforms
        self.tree_mixer = tree_mixer

        if min_instance_proportion_per_tile is not None and not 0 < min_instance_proportion_per_tile <= 1:
            raise ValueError(
                f"If specified, 'min_instance_proportion_per_tile' must be in (0, 1], "
                f"got {min_instance_proportion_per_tile}."
            )

        # if not set, effectively only require one point per instance in a tile
        self._min_instance_prop_per_tile = min_instance_proportion_per_tile or 1e-6
        self._instance_sizes: Optional[npt.NDArray] = None
        self._instance_origins: Optional[npt.NDArray] = None
        self._instance_shapes: Optional[npt.NDArray] = None
        self._instance_tiles: List[List[Tuple[int, int]]] = []

        self._instance_origin_columns = ["origin_x", "origin_y", "origin_z"]
        self._instance_shape_columns = ["width", "height"]

        self._generator: Optional[np.random.Generator] = None
        self.set_generator(generator)

        self._columns = ["x", "y", "z"]
        if columns is not None:
            columns = [column for column in columns if column not in ["x", "y", "z"]]
            self._columns.extend(columns)
        self._extra_columns = [] if extra_columns is None else extra_columns

        self._tile_width_files = tile_width
        self._buffer_width_files = buffer_width if stage != "train" else 0.0
        self.tile_origin = point_cloud.xyz()[:, :2].min(axis=0)
        self._tiles: Dict[Tuple[int, int], PointCloud] = {}
        self._tile_columns: List[str] = []
        self._tile_row_ranges: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._tiles_h5file: Optional[h5py.File] = None

        point_cloud_hash = self._hash_point_cloud(point_cloud)
        self._point_cloud_len = len(point_cloud)
        self.dataset_id = dataset_id

        tiles_dir = Path(cache_dir) / "tiles"
        tiles_dir.mkdir(parents=True, exist_ok=True)
        self._tiles_path = (
            tiles_dir / f"{point_cloud_hash}"
            f"_{point_cloud.identifier.replace('/', '_') if point_cloud.identifier is not None else ''}.h5"
        )

        self._preprocess_point_cloud(point_cloud, in_memory, overwrite_cache)
        del point_cloud  # only keep tiles (potentially in memory), not full point cloud

    def _valid_instance_mask(self, instance_ids: Union[pd.Series, npt.NDArray]) -> Union[pd.Series, npt.NDArray]:
        """
        Returns:
            Mask for valid instance IDs, excluding :code:`invalid_instance_id` and :code:`unlabeled_instance_id`
            (constructor arguments).
        """

        mask = instance_ids != self._invalid_instance_id
        if self._unlabeled_instance_id is not None:
            mask = np.logical_and(mask, instance_ids != self._unlabeled_instance_id)
        return mask

    def _check_columns(
        self,
        point_cloud: PointCloud,
        semantic_segmentation_target_column: str,
        instance_segmentation_target_column: str,
        mask_column: Optional[str],
    ):
        """
        Checks whether the given point cloud is missing any column required as per :code:`self._task`,
        :code:`self._stage` or :code:`mask_column`. All arguments not explicitly stated in this description are
        explained individually in this class' constructor description.

        Args:
            point_cloud: A freshly loaded point cloud whose present columns are to be checked.

        Raises:
            ValueError:
                | If the given point cloud does not contain all required ground truth labels
                  (:code:`instance_segmentation_target_column`, :code:`semantic_segmentation_target_column`) depending
                  on :code:`task` and :code:`stage`.
                | If :code:`mask_column` is specified, but not present in the given point cloud's columns.
                | If instance IDs are present in the point cloud, but the valid ones do not form a consecutive range
                  starting from 0 (only checked if :code:`stage` != :code:`"predict"`).
        """

        pc_id = point_cloud.identifier

        if self._stage != "predict":
            if self._task in ["semantic_segmentation", "panoptic_segmentation"] and (
                semantic_segmentation_target_column not in point_cloud.columns
            ):
                raise ValueError(f"Point cloud '{pc_id}' does not contain the 'semantic_segmentation_target_column'.")

            if self._task in ["instance_segmentation", "panoptic_segmentation"] and (
                instance_segmentation_target_column not in point_cloud.columns
            ):
                raise ValueError(f"Point cloud '{pc_id}' does not contain the 'instance_segmentation_target_column'.")

            if self._instance_segmentation_target_column in point_cloud.columns:
                unique_instance_ids = np.unique(point_cloud[self._instance_segmentation_target_column])
                unique_instance_ids = unique_instance_ids[self._valid_instance_mask(unique_instance_ids)]
                if not np.array_equal(
                    unique_instance_ids, np.arange(len(unique_instance_ids)) + self._start_instance_id
                ):
                    raise ValueError(
                        "If available, the valid instance IDs must form a consecutive range starting from invalid "
                        + "instance ID + 1."
                    )

        if mask_column is not None and mask_column not in point_cloud.columns:
            raise ValueError(f"Point cloud '{pc_id}' does not contain the 'mask_column'.")

    def _hash_point_cloud(self, point_cloud: PointCloud) -> str:
        """
        Computes a hash of a point cloud that can be used as an identifier for caching.

        Args:
            point_cloud: Point cloud for which to compute the hash.

        Returns:
            Hash of the point cloud.
        """

        point_cloud_properties = [
            str(point_cloud.identifier),
            *point_cloud.columns,
            str(len(point_cloud)),
            str(point_cloud.head(2)),
            str(point_cloud.tail(2)),
            str(point_cloud.xyz().mean(axis=0)),
            str(self._tile_width_files),
            str(self._buffer_width_files),
            str(self._min_instance_prop_per_tile),
        ]
        if self._task in ["instance_segmentation", "panoptic_segmentation"]:
            point_cloud_properties.extend([str(self._invalid_instance_id), str(self._unlabeled_instance_id)])

        return hashlib.md5("".join(point_cloud_properties).encode("utf-8")).hexdigest()[:20]

    def _point_cloud_identifier(self, point_cloud_type: str, key: Union[int, Tuple[int, int]]) -> str:
        """
        Creates a unique identifier for a given point cloud type and its key.

        Args:
            point_cloud_type: The type of the point cloud to create an identifier for, e.g., a tile or an instance.
            key: Key of the point cloud, which can either represent an integer index or a two-dimensional grid position.

        Returns:
            Unique identifier of the given point cloud tile.
        """

        key_id = str(key) if isinstance(key, int) else f"{key[0]}_{key[1]}"
        return f"{self.dataset_id}{'_' if len(self.dataset_id) > 0 else ''}{point_cloud_type}_{key_id}"

    def _update_instance_data_per_tile(  # pylint: disable=too-many-positional-arguments
        self,
        tile_idx: Tuple[int, int],
        tile: PointCloud,
        relevant_instance_points_mask: npt.NDArray,
        instance_num_points: npt.NDArray,
        all_instance_tiles: List[List[Tuple[int, int]]],
    ) -> Tuple[npt.NDArray, List[List[Tuple[int, int]]]]:
        r"""
        Determines the instances contained in a given point cloud tile and for which of these instances a sufficient
        proportion of points is present in the tile according to :code:`min_instance_proportion_per_tile`. Updates a
        corresponding point relevance mask as well as a list of tile grid indices for all present instances and those
        instances with a sufficient proportion of points, respectively.

        Args:
            tile_idx: The grid index of the tile.
            tile: The tile for which to determine the instances and their present proportion of points.
            relevant_instance_points_mask: Boolean mask over all points to indicate their relevance for any instance
                according to :code:`min_instance_proportion_per_tile`. This mask is modified inplace by this method.
            instance_num_points: Number of points belonging to each instance.
            all_instance_tiles: For all instances, list of the grid indices of the tiles including any point of them.
                This list is modified inplace by this method.

        Returns: A tuple with the following elements:
            :code:`relevant_instance_points_mask`: Updated point relevance mask.
            :code:`all_instance_tiles`: Updated list of tile grid indices for all instances.

        Shape:
            - :code:`relevant_instance_points_mask`: :math:`(N)`
            - :code:`instance_num_points`: :math:`(I)`
            - :code:`all_instance_tiles`: List of length :math:`I` where each element is a list of length :math:`T_i`

            | where
            |
            | :math:`N` = number of total points
            | :math:`I` = number of total instances
            | :math:`T_i` = number of tiles in which the i-th instance is included
        """

        tile_instance_ids = tile[self._instance_segmentation_target_column]
        valid_tile_instance_indices = (
            tile_instance_ids[self._valid_instance_mask(tile_instance_ids)] - self._start_instance_id
        )
        tile_instance_counts = np.bincount(valid_tile_instance_indices, minlength=len(all_instance_tiles))
        tile_instance_prop = tile_instance_counts / instance_num_points

        present_instance_indices = np.flatnonzero(tile_instance_prop)
        relevant_instance_indices = present_instance_indices[
            tile_instance_prop[present_instance_indices] >= self._min_instance_prop_per_tile
        ]
        relevant_instance_points_indices = tile.loc[
            tile_instance_ids.isin(relevant_instance_indices + self._start_instance_id), "point_indices"
        ].to_numpy()

        relevant_instance_points_mask[relevant_instance_points_indices] = True
        for instance_idx in relevant_instance_indices:
            self._instance_tiles[instance_idx].append((tile_idx[0], tile_idx[1]))
        for instance_idx in present_instance_indices:
            all_instance_tiles[instance_idx].append((tile_idx[0], tile_idx[1]))

        return relevant_instance_points_mask, all_instance_tiles

    def _compute_instance_origins_and_shapes(
        self,
        point_cloud: PointCloud,
        relevant_instance_points_mask: npt.NDArray,
        all_instance_tiles: List[List[Tuple[int, int]]],
    ):
        r"""
        For each instance of the point cloud, computes the corresponding origin and shape as described in
        :code:`self.instance_origins_and_shapes`. Also, in case no point cloud tile fulfills the threshold set by
        :code:`self._min_instance_prop_per_tile` for an instance, all tiles containing at least one point of the
        respective instance are marked as relevant tiles instead.

        Args:
            point_cloud: Point cloud for which to compute the origins and shapes of all of its instances.
            relevant_instance_points_mask: Boolean mask over all points to indicate their relevance for any instance.
            all_instance_tiles: For all instances, list of the grid indices of the tiles including any point of them.

        Shape:
            - :code:`relevant_instance_points_mask`: :math:`(N)`
            - :code:`all_instance_tiles`: List of length :math:`I` where each element is a list of length :math:`T_i`

            | where
            |
            | :math:`N` = number of points
            | :math:`I` = number of instances
            | :math:`T_i` = number of tiles in which the i-th instance is included

        Raises:
            RuntimeError: If :code:`self._instance_origins` or :code:`self._instance_shapes` is :code:`None` when
                calling the method.
        """

        if self._instance_origins is None or self._instance_shapes is None:
            raise RuntimeError(
                "self._instance_origins and  self._instance_shapes must not be None when computung instance data."
            )

        for instance_idx, tiles in enumerate(all_instance_tiles):
            instance_mask: Union[pd.Series, npt.NDArray] = (
                point_cloud[self._instance_segmentation_target_column] == self._start_instance_id + instance_idx
            )
            # consider only its relevant points, if an instance is present in at least one tile, else all
            if len(self._instance_tiles[instance_idx]) > 0:
                instance_mask = np.logical_and(instance_mask, relevant_instance_points_mask)
            else:
                self._instance_tiles[instance_idx] = tiles

            instance_xyz = point_cloud.loc[instance_mask].xyz()
            instance_center_xy = instance_xyz[:, :2].mean(axis=0)
            instance_min_z = instance_xyz[:, 2].min(axis=0)
            self._instance_origins[instance_idx] = np.concatenate((instance_center_xy, np.array([instance_min_z])))

            width = np.linalg.norm(instance_xyz[:, :2] - instance_center_xy, axis=1).max()
            height = instance_xyz[:, 2].max(axis=0) - instance_min_z
            self._instance_shapes[instance_idx] = np.array([width, height])

    def _tile_cache_file(self) -> h5py.File:
        """
        Returns:
            Lazily opened read-only HDF5 handle for the tile cache file.
        """

        if self._tiles_h5file is None:
            self._tiles_h5file = h5py.File(self._tiles_path, "r")
        return self._tiles_h5file

    def _close_tile_cache_file(self) -> None:
        """
        Closes the cached HDF5 handle for the tile cache file, if open.
        """

        if self._tiles_h5file is not None:
            self._tiles_h5file.close()
            self._tiles_h5file = None

    def _load_tile_cache_metadata(self) -> None:
        """
        Loads tile-cache metadata and instance metadata from disk into memory.
        """
        with h5py.File(self._tiles_path, "r") as h5file:
            tile_points = h5file["tile_points"]
            self._tile_columns = list(cast(tuple[str, ...], tile_points.dtype.names) or [])  # pylint: disable=no-member

            tile_index = h5file["tile_index"][:]
            self._tile_row_ranges = {
                (int(tile_info["tile_x"]), int(tile_info["tile_y"])): (
                    int(tile_info["start"]),
                    int(tile_info["end"]),
                )
                for tile_info in tile_index
            }

            if "instance_sizes" in h5file:
                self._instance_sizes = h5file["instance_sizes"][:]

            if "instance_origins" in h5file:
                self._instance_origins = h5file["instance_origins"][:]

            if "instance_shapes" in h5file:
                self._instance_shapes = h5file["instance_shapes"][:]

            if "instance_tile_offsets" in h5file and "instance_tiles" in h5file:
                offsets = h5file["instance_tile_offsets"][:]
                instance_tiles = h5file["instance_tiles"][:]
                self._instance_tiles = []
                for start, end in zip(offsets[:-1], offsets[1:]):
                    self._instance_tiles.append(
                        [(int(tile_idx[0]), int(tile_idx[1])) for tile_idx in instance_tiles[start:end]]
                    )

    def _tile_cache_is_complete(self) -> bool:
        """
        Returns:
            Whether the on-disk tile cache exists and is complete.
        """
        try:
            with h5py.File(self._tiles_path, "r") as h5file:
                return h5file.attrs.get("complete", False)
        except Exception:  # pylint: disable=broad-except
            return False

    def _preprocess_point_cloud(  # pylint: disable=too-many-locals, too-many-statements, too-many-branches
        self, point_cloud: PointCloud, in_memory: bool, overwrite_cache: bool
    ):
        """
        If not already done so or if overwriting the cache, regularly tiles a point cloud and computes its
        instance-related data. The tiles are written to disk and, if :code:`in_memory` is :code:`True`, also directly
        loaded into memory. The instance data is always loaded into memory.

        Args:
            point_cloud: Point cloud to be regularly tiled and whose instance data is to be computed, or whose tiles and
                instance data to load.
            in_memory: Whether the tiles should also be kept in or loaded into memory.
            overwrite_cache: Whether already cached tiles and instance data on disk should be ignored and overwritten.
        """

        tiles_are_complete = self._tile_cache_is_complete()

        if not tiles_are_complete or overwrite_cache:
            unique_tile_indices, _, point_indices_per_tile = tile_point_cloud(
                points=point_cloud.xyz(),
                tile_width=self._tile_width_files,
                buffer_width=self._buffer_width_files,
                dim=2,
                point_origin=self.tile_origin,
                return_points_per_tile=True,
            )

            preprocess_instances = False
            if self._task in ["instance_segmentation", "panoptic_segmentation"] and self._stage != "predict":
                instance_ids = point_cloud[self._instance_segmentation_target_column]
                instance_indices = instance_ids[self._valid_instance_mask(instance_ids)] - self._start_instance_id
                instance_num_points = np.bincount(instance_indices)
                num_instances = len(instance_num_points)

                self._instance_sizes = instance_num_points

                # instance origins and shapes are only needed for tree mixing during training
                if num_instances > 0 and self._stage == "train":
                    preprocess_instances = True
                    relevant_instance_points_mask = np.zeros(len(point_cloud), dtype=bool)
                    self._instance_origins = np.full((num_instances, len(self._instance_origin_columns)), np.nan)
                    self._instance_shapes = np.full((num_instances, len(self._instance_shape_columns)), np.nan)
                    self._instance_tiles = cast(List[List[Tuple[int, int]]], [[] for _ in range(num_instances)])
                    all_instance_tiles: List[List[Tuple[int, int]]] = [[] for _ in range(num_instances)]
            self._tile_columns = [*point_cloud.columns, "point_indices", "downsampled_point_indices"]
            tile_point_dtype = point_cloud.structured_dtype(
                extra_fields=[
                    ("point_indices", np.dtype(np.int64)),
                    ("downsampled_point_indices", np.dtype(np.int64)),
                ]
            )
            tile_index_dtype = np.dtype(
                [("tile_x", np.int64), ("tile_y", np.int64), ("start", np.int64), ("end", np.int64)]
            )
            tile_index_entries = np.empty(len(unique_tile_indices), dtype=tile_index_dtype)
            self._tile_row_ranges = {}
            tile_sizes = [len(indices) for indices in cast(List[npt.NDArray], point_indices_per_tile)]
            total_num_tile_points = int(np.sum(tile_sizes, dtype=np.int64))

            with h5py.File(self._tiles_path, "w") as h5file:
                h5file.attrs["complete"] = False
                # the chunk size is capped since very large chunks can crash HDF5's filter pipeline
                chunk_rows = max(1, int(np.median(tile_sizes)))
                chunk_rows = min(chunk_rows, max(1, self._max_chunk_bytes // tile_point_dtype.itemsize))
                chunk_rows = min(chunk_rows, max(total_num_tile_points, 1))
                tile_points_dataset = h5file.create_dataset(
                    "tile_points",
                    shape=(total_num_tile_points,),
                    dtype=tile_point_dtype,
                    chunks=(chunk_rows,),
                    shuffle=True,
                )
                desc = (
                    f"Tiling point cloud{(' ' + self.dataset_id) if len(self.dataset_id) > 0 else ''} "
                    f"{'and collecting its instances...' if preprocess_instances else '...'}"
                )
                num_written_points = 0
                for tile_list_idx, (tile_idx, point_indices) in enumerate(
                    tqdm(zip(unique_tile_indices, cast(List[npt.NDArray], point_indices_per_tile)), desc=desc)
                ):
                    tile = cast(PointCloud, point_cloud.iloc[point_indices].copy())
                    if "full_resolution_index" in tile.columns:
                        tile["point_indices"] = tile["full_resolution_index"].to_numpy(dtype=np.int64)
                        tile["downsampled_point_indices"] = point_indices
                    elif "voxel_index" in tile.columns:
                        tile["point_indices"] = point_indices
                        tile["downsampled_point_indices"] = tile["voxel_index"].to_numpy(dtype=np.int64)
                    else:
                        # during training, no index columns are loaded, so the point indices also serve as indices into
                        # the downsampled point cloud
                        tile["point_indices"] = point_indices
                        tile["downsampled_point_indices"] = point_indices
                    tile.identifier = self._point_cloud_identifier("tile", (tile_idx[0], tile_idx[1]))

                    tile_array = tile.to_structured_array(dtype=tile_point_dtype)
                    start_idx = num_written_points
                    end_idx = start_idx + len(tile_array)
                    tile_points_dataset[start_idx:end_idx] = tile_array

                    tile_index_entries[tile_list_idx] = (tile_idx[0], tile_idx[1], start_idx, end_idx)
                    self._tile_row_ranges[(int(tile_idx[0]), int(tile_idx[1]))] = (start_idx, end_idx)
                    num_written_points = end_idx

                    if in_memory:
                        self._tiles[(tile_idx[0], tile_idx[1])] = tile

                    if preprocess_instances:
                        relevant_instance_points_mask, all_instance_tiles = self._update_instance_data_per_tile(
                            tile_idx, tile, relevant_instance_points_mask, instance_num_points, all_instance_tiles
                        )

                h5file.create_dataset("tile_index", data=tile_index_entries)

                if self._task in ["instance_segmentation", "panoptic_segmentation"] and self._stage != "predict":
                    h5file.create_dataset("instance_sizes", data=cast(npt.NDArray, self._instance_sizes))

                    if preprocess_instances:
                        self._compute_instance_origins_and_shapes(
                            point_cloud, relevant_instance_points_mask, all_instance_tiles
                        )
                        h5file.create_dataset(
                            "instance_origins",
                            data=cast(npt.NDArray, self._instance_origins),
                            shuffle=True,
                        )
                        h5file.create_dataset(
                            "instance_shapes",
                            data=cast(npt.NDArray, self._instance_shapes),
                            shuffle=True,
                        )

                        # for each instance, we store a list of the tiles that contain parts of the instance
                        # since the index lists for different instances may have a different length, we flatten them
                        # into a single array and store offsets indicating where the information for each tile starts
                        instance_tile_offsets = np.zeros(len(self._instance_tiles) + 1, dtype=np.int64)
                        num_instance_tiles = 0
                        for instance_idx, instance_tiles in enumerate(self._instance_tiles):
                            num_instance_tiles += len(instance_tiles)
                            instance_tile_offsets[instance_idx + 1] = num_instance_tiles

                        instance_tiles_array = np.empty((num_instance_tiles, 2), dtype=np.int64)
                        current_offset = 0
                        for instance_tile_list in self._instance_tiles:
                            next_offset = current_offset + len(instance_tile_list)
                            if next_offset > current_offset:
                                instance_tiles_array[current_offset:next_offset] = np.asarray(
                                    instance_tile_list, dtype=np.int64
                                )
                            current_offset = next_offset

                        h5file.create_dataset("instance_tile_offsets", data=instance_tile_offsets)
                        h5file.create_dataset("instance_tiles", data=instance_tiles_array, shuffle=True)

                h5file.attrs["complete"] = True

        else:
            self._load_tile_cache_metadata()
            if in_memory:
                self.load_tiles()

    def _get_tiles_by_index(  # pylint: disable=too-many-locals, too-many-branches
        self, tile_indices: List[Tuple[int, int]]
    ) -> PointCloud:
        """
        Loads all requested point cloud tiles from disk or memory, based on the given grid indices. Only present and
        unique tiles are returned, so invalid, missing or duplicate indices are ignored.

        Args:
            tile_indices: A list of the requested tiles' grid indices.

        Returns:
            A point cloud representing all present and unique requested tiles, or an empty point cloud in case no
            tile is present. The point cloud uses this dataset object's ID as identifier.
        """
        unique_tile_indices = list(dict.fromkeys(tile_indices))
        if len(self._tiles) > 0:  # tiles are already in memory
            tiles = []
            for tile_idx in unique_tile_indices:
                if (tile_idx[0], tile_idx[1]) in self._tiles:
                    tiles.append(self._tiles[(tile_idx[0], tile_idx[1])])

            if len(tiles) == 0:
                return PointCloud([], columns=self._tile_columns, identifier=self.dataset_id)

            concat_tiles = pd.concat(cast(List[pd.DataFrame], tiles))
            if self._stage != "train":  # beware duplicate points due to applied buffer
                concat_tiles = concat_tiles.drop_duplicates(subset=["point_indices"], ignore_index=True)
            return PointCloud(concat_tiles, identifier=self.dataset_id)

        tile_points = self._tile_cache_file()["tile_points"]
        row_ranges = []
        for tile_idx in unique_tile_indices:
            row_range = self._tile_row_ranges.get((tile_idx[0], tile_idx[1]))
            if row_range is not None:
                row_ranges.append(row_range)

        if len(row_ranges) == 0:
            return PointCloud([], columns=self._tile_columns, identifier=self.dataset_id)

        row_ranges.sort(key=lambda row_range: row_range[0])
        coalesced_ranges = [list(row_ranges[0])]
        for start_idx, end_idx in row_ranges[1:]:
            previous_range = coalesced_ranges[-1]
            if start_idx <= previous_range[1]:
                previous_range[1] = max(previous_range[1], end_idx)
            else:
                coalesced_ranges.append([start_idx, end_idx])

        tile_arrays = [tile_points[start_idx:end_idx] for start_idx, end_idx in coalesced_ranges]
        if len(tile_arrays) == 1:
            combined_tiles = tile_arrays[0]
        else:
            combined_tiles = np.concatenate(tile_arrays)

        if self._stage != "train":  # beware duplicate points due to applied buffer
            _, unique_indices = np.unique(combined_tiles["point_indices"], return_index=True)
            combined_tiles = combined_tiles[np.sort(unique_indices)]

        return PointCloud.from_structured_array(combined_tiles, identifier=self.dataset_id)

    def _fetch_tiles(self, query_point: npt.NDArray) -> PointCloud:  # pylint: disable=too-many-locals
        r"""
        Fetches all point cloud tiles, which are within reach of the specified query point of the desired model input
        tile. The search for neighbor tiles is based on :code:`self._query_radius`and :code:`self._buffer_width`, yet
        no final cropping to these bounds is performed. The result depends on whether the train mode is activated or
        deactivated, as only in the latter case a buffer is applied around the saved point cloud tiles.

        Args:
            query_point: The center point of the model input tile, which is used to search for all neighbor tiles.

        Returns:
            A point cloud representing all tiles within reach of the query point, or an empty point cloud in case no
            tile is within reach. The point cloud uses this dataset object's ID as identifier.

        Shape:
            - :code:`query_point`: :math:`(D)`

            | where
            |
            | :math:`D` = number of coordinate dimensions
        """

        tile_idx = np.floor((query_point - self.tile_origin) / self._tile_width_files).astype(np.int64)
        tile_center = self.tile_origin + tile_idx * self._tile_width_files + self._tile_width_files / 2

        if self._stage == "train":
            search_radius = np.sqrt(2) * (self._query_radius + self._buffer_width)
            dist_query_to_tile_center = float(np.linalg.norm(query_point - tile_center, ord=np.inf))
            max_offset = np.round((search_radius + dist_query_to_tile_center) / self._tile_width_files)
            offsets = np.transpose(np.mgrid[-max_offset : max_offset + 1, -max_offset : max_offset + 1])
            offsets = offsets.reshape(-1, 2)
            tile_starts = self.tile_origin + (tile_idx + offsets) * self._tile_width_files
            tile_widths = np.full((len(tile_starts), 2), fill_value=self._tile_width_files, dtype=np.float32)
            intersects = circles_intersect_rectangles(
                np.expand_dims(query_point, 0), np.expand_dims(search_radius, 0), tile_starts, tile_widths
            )
            tile_indices_to_load_np = tile_idx + offsets[intersects.reshape(-1)]
        else:
            # no max_offset needed in this case, since non-training tiles contain full buffer
            offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
            offsets = np.unique(offsets * ((query_point - tile_center) != 0), axis=0)
            offsets = offsets * np.where((query_point - tile_center) < 0, -1, 1)
            tile_indices_to_load_np = tile_idx + offsets

        tile_indices_to_load = [(int(tile_idx[0]), int(tile_idx[1])) for tile_idx in tile_indices_to_load_np]
        return self._get_tiles_by_index(tile_indices_to_load)

    def __getitem__(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self, query_point: npt.NDArray
    ) -> Dict[str, Union[str, npt.NDArray, Dict[int, float]]]:
        r"""
        Retrieves a tile with a certain center point, specified by its coordinates, and returns the information about
        all points contained in that tile.

        Args:
            query_point: The center coordinates of the tile to be returned.

        Returns: A dictionary representing the tile. The dictionary has the following keys:
            - :code:`"points"`: Coordinates and features of the points in the tile, :code:`max_points_per_tile` points
              are kept at maximum.
            - :code:`"indices"`: Indices of the points in the tile with respect to the entire point cloud.
            - :code:`"is_in_center"`: A boolean array indicating which elements of :code:`points` are in the center
              region of the tile.
            - :code:`"is_in_overlap"`: A boolean array indicating which elements of :code:`points` are in region that
              overlap with neighboring tiles. Only provided if :code:`return_overlap_mask` (constructor argument) is
              :code:`True`.
            - :code:`"is_in_buffer"`: A boolean array indicating which elements of :code:`points` are in the buffer
              region of the tile.  Only provided if :code:`buffer_width` (constructor argument) is not zero.
            - :code:`"points_not_selected"`: Coordinates and features of points in the tile that were discarded because
              the number of points in the tile is greater than :code:`max_points_per_tile` or they were masked by
              :code:`mask_column`.
            - :code:`"indices_not_selected"`: Indices of points in the tile that were discarded because the number of
              points in the tile is greater than :code:`max_points_per_tile`.
            - :code:`"is_in_center_not_selected"`: A boolean array indicating which elements of
              :code:`points_not_selected` are in the center region of the tile.
            - :code:`"is_in_overlap_not_selected"`: A boolean array indicating which elements of
              :code:`points_not_selected` are in region that overlap with neighboring tiles. Only provided if
              :code:`return_overlap_mask` (constructor argument) is :code:`True`.
            - :code:`"is_in_buffer_not_selected"`: A boolean array indicating which elements of
              :code:`points_not_selected` are in the buffer region of the tile. Only provided if :code:`buffer_width`
              (constructor argument) is not zero.
            - :code:`"semantic_segmentation_target"`: Ground-truth semantic class ID of each point in the tile. The key
              is only provided if :code:`task` is :code:`"semantic_segmentation"` or :code:`"panoptic_segmentation"` and
              :code:`stage` != :code:`"predict"`.
            - :code:`"semantic_segmentation_target_not_selected"`: Ground-truth semantic class ID of each point in
              :code:`"points_not_selected"`. The key is only provided if :code:`task` is
              :code:`"semantic_segmentation"` or :code:`"panoptic_segmentation"` and
              :code:`stage` != :code:`"predict"`.
            - :code:`"instance_segmentation_target"`: Ground-truth instance ID of each point in the tile. The key is
              only provided i :code:`task` is :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"` and
              :code:`stage` != :code:`"predict"`.
            - :code:`"instance_segmentation_target_not_selected"`: Ground-truth instance ID of each point in
              :code:`"points_not_selected"`. The key is only provided i :code:`task` is
              :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"` and
              :code:`stage` != :code:`"predict"`.
            - :code:`"instance_segmentation_offset_target"`: Offset vectors between each point in the tile and the
              corresponding instance center. For points not assigned to any instance, the offset vector is set to
              :math:`[-1, -1, -1]`. The key is only provided if :code:`return_instance_offsets` (constructor argument)
              is :code:`True` and :code:`task` is :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"` and
              :code:`stage` != :code:`"predict"`.
            - :code:`"instance_size_ratios"`: Dictionary mapping each instance ID in the tile to the ratio of the number
              of points of that instance in the current point cloud tile and its total number of points. The key is only
              provided if :code:`return_instance_size_ratios` (constructor argument) is :code:`True` and :code:`task` is
              :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"` and :code:`stage` != :code:`"predict"`.

        Raises:
            ValueError: If not exactly one center point is specified or if it contains less than two dimensions.

        Shape:
            - :code:`query_point`: :math:`(D)`
            - Output:
                - :code:`"points"`: :math:`(N, 3 + D)`
                - :code:`"indices"`: :math:`(N)`
                - :code:`"points_not_selected"`: :math:`(N', 3 + D)`
                - :code:`"indices_not_selected"`: :math:`(N')`
                - :code:`"semantic_segmentation_target"`: (N) (optional)
                - :code:`"semantic_segmentation_target_not_selected"`: (N') (optional)
                - :code:`"instance_segmentation_target"`: (N) (optional)
                - :code:`"instance_segmentation_target_not_selected"`: (N') (optional)
                - :code:`"instance_segmentation_offset_target"`: (N, 3) (optional)
            |
            | where
            |
            | :math:`D` = number of feature dimensions
            | :math:`N` = number of points in the output tile
            | :math:`N'` = number of points that were discarded from the tile
        """

        if query_point.ndim != 1 or len(query_point) < 2:
            raise ValueError("Invalid shape for query_point.")

        query_point = query_point[:2]

        rotation_seed = int(self._generator.integers(sys.maxsize))  # type: ignore[union-attr]

        reachable_tiles = self._fetch_tiles(query_point)

        point_cloud, is_in_center, is_in_overlap, is_in_buffer = self._crop_input_tile(
            reachable_tiles, query_point, rotation_seed
        )

        instance_sizes: Optional[Dict[int, int]] = None

        if (
            self._return_instance_size_ratios
            and self._task in ["instance_segmentation", "panoptic_segmentation"]
            and self._stage != "predict"
        ):
            point_cloud_instance_ids = point_cloud[self._instance_segmentation_target_column].to_numpy(dtype=np.int64)
            instance_sizes = {}
            for instance_id in np.unique(point_cloud_instance_ids):
                if instance_id in [self._invalid_instance_id, self._unlabeled_instance_id]:
                    continue
                instance_sizes[instance_id] = cast(npt.NDArray, self._instance_sizes)[
                    instance_id - self._start_instance_id
                ]

        if self.tree_mixer is not None:
            point_cloud, switched_ids, inserted_instance_sizes = self.tree_mixer(point_cloud)

            if instance_sizes is not None:
                for switched_id, inserted_instance_size in zip(switched_ids, inserted_instance_sizes):
                    if inserted_instance_size > 0:
                        instance_sizes[int(switched_id)] = int(inserted_instance_size)
                    else:
                        instance_sizes.pop(int(switched_id), None)

            point_cloud, is_in_center, is_in_overlap, is_in_buffer = self._crop_input_tile(
                point_cloud, query_point, rotation_seed
            )

        if len(point_cloud) > 0 and self._transforms is not None:
            for transform in self._transforms:
                point_cloud = transform(point_cloud)

        permutation = self._generator.permutation(len(point_cloud))  # type: ignore[union-attr]
        point_cloud = cast(PointCloud, point_cloud.iloc[permutation])
        is_in_center = is_in_center[permutation]
        if is_in_overlap is not None:
            is_in_overlap = is_in_overlap[permutation]
        if is_in_buffer is not None:
            is_in_buffer = is_in_buffer[permutation]

        if self._mask_column is not None:
            mask = point_cloud[self._mask_column].to_numpy(dtype=bool)
        else:
            mask = np.ones(len(point_cloud), dtype=bool)

        if self._max_points_per_tile is not None and mask.sum() > self._max_points_per_tile:
            center_points_masked = is_in_center[mask]
            center_points_to_draw = math.ceil(
                self._max_points_per_tile * center_points_masked.sum() / len(center_points_masked)
            )
            buffer_points_to_draw = max(self._max_points_per_tile - center_points_to_draw, 0)

            center_mask = np.logical_and(is_in_center, mask)
            center_draw_mask = np.ones(center_mask.sum(), dtype=bool)
            center_draw_mask[center_points_to_draw:] = False
            mask[center_mask] = center_draw_mask

            non_center_mask = np.logical_and(~is_in_center, mask)
            non_center_draw_mask = np.ones(non_center_mask.sum(), dtype=bool)
            non_center_draw_mask[buffer_points_to_draw:] = False
            mask[non_center_mask] = non_center_draw_mask

        return self._create_model_input_dict(
            point_cloud, query_point, is_in_center, is_in_overlap, is_in_buffer, mask, instance_sizes=instance_sizes
        )

    def _compute_instance_offsets(self, points: PointCloud, instance_ids: npt.NDArray) -> npt.NDArray:
        r"""
        Computes offset vectors between each point and its corresponding instance center.

        Args:
            points: Input point cloud.
            instance_ids: Instance ID of each point.

        Returns:
            Offset vectors.

        Shape:
            - :code:`points`: :math:`(N, D)`
            - :code:`instance_ids`: :math:`(N)`
            - Output: :math:`(N, 3)`

            | where
            |
            | :math:`N` = number of points
            | :math:`D` = number of coordinate dimensions
        """

        remapped_instance_ids = np.full(len(points), fill_value=-1, dtype=np.int64)
        unique_instance_ids = np.unique(instance_ids)
        unique_instance_ids = unique_instance_ids[self._valid_instance_mask(unique_instance_ids)]
        instance_centers = np.zeros((len(unique_instance_ids), 3), dtype=np.float64)
        for idx, instance_id in enumerate(unique_instance_ids):
            instance_mask = instance_ids == instance_id
            instance_points = cast(PointCloud, points[instance_mask])
            remapped_instance_ids[instance_mask] = idx
            if self._get_instance_center is None:
                instance_centers[idx] = instance_points.xyz().mean(axis=0)
            else:
                instance_centers[idx] = self._get_instance_center(instance_points)

        instance_indices = np.flatnonzero(remapped_instance_ids != -1)
        offsets = np.full((len(points), 3), fill_value=-1, dtype=np.float32)
        offsets[instance_indices] = (
            instance_centers[remapped_instance_ids[instance_indices]] - points.xyz()[instance_indices]
        )

        return offsets

    def _crop_input_tile(
        self, point_cloud: PointCloud, center_point: npt.NDArray, rotation_seed: int
    ) -> Tuple[PointCloud, npt.NDArray, Optional[npt.NDArray], Optional[npt.NDArray]]:
        r"""
        Selects and extracts a tile from the given point cloud using this dataset's :code:`tile_width` and
        :code:`buffer_width` (constructor arguments) around the given center point. If :code:`self._stage` is
        :code:`"train"`, the extracted tile is randomly rotated around the z-axis, otherwise the tile is aligned with
        the x- and y-axes.

        Args:
            point_cloud: The point cloud from which to extract a tile.
            center_point: The point at which to center the tile to extract.
            rotation_seed: Seed for randomly sampling the tile rotation angle during training.

        Returns: A tuple with the following elements:
            :code:`tile`: Extracted point cloud tile
            :code:`is_in_center`: A boolean array indicating which tile points lie in the center region of the tile.
                The extent of the center region is defined by :code:`center_width` or :code:`tile_width` if
                :code:`center_width` is :code:`None`.
            :code:`is_in_overlap`: A boolean array indicating which tile points lie in regions that overlap with
                neighboring tiles. The width of the overlap is defined by the difference between :code:`tile_width` and
                :code:`center_width` and by :code:`bufer_width`. If :code:`return_overlap_mask` (constructor argument)
                is :code:`False`, :code:`None` is returned instead.
            :code:`is_in_buffer`: A boolean array indicating which tile points lie in the buffer region of the tile.
                If :code:`buffer_width` is zero, :code:`None` is returned instead.

        Shape:
            - :code:`query_point`: :math:`(2)`
            - Output:
                - :code:`tile`: `(N, D)`
                - :code:`is_in_center`: :math:`(N)`

              | where
              |
              | :math:`N` = number of points in the cropped point cloud tile
              | :math:`D` = number of point features
        """

        if len(point_cloud) == 0:
            is_in_overlap = None
            is_in_buffer = None

            if self._buffer_width > 0:
                is_in_buffer = np.empty((0,), dtype=bool)
            if self._return_overlap_mask:
                is_in_overlap = np.empty((0,), dtype=bool)

            return point_cloud, np.empty((0,), dtype=bool), is_in_overlap, is_in_buffer

        xy = point_cloud.xyz()[:, :2] - center_point

        if self._stage == "train":
            generator = np.random.default_rng(seed=rotation_seed)
            rotation = RandomRotate(generator=generator, inplace=True)
            point_cloud_copy = cast(PointCloud, point_cloud.copy())
            point_cloud_copy.loc[:, ["x", "y"]] = xy.astype(point_cloud_copy["x"].dtype)
            point_cloud_copy = rotation(point_cloud_copy)

            xy = point_cloud_copy.xyz()[:, :2]

        is_in_tile = cast(npt.NDArray, (np.abs(xy) <= self._query_radius + self._buffer_width).all(axis=-1))

        point_cloud = cast(PointCloud, point_cloud[is_in_tile].copy())
        xy = xy[is_in_tile]

        center_radius = self._center_radius if self._center_radius is not None else self._query_radius

        if self._center_radius is not None:
            overlap_radius = self._center_radius - (self._query_radius - self._center_radius) - self._buffer_width
        else:
            overlap_radius = self._query_radius - self._buffer_width

        is_in_center = cast(npt.NDArray, (np.abs(xy) <= center_radius).all(axis=-1))

        is_in_overlap = None
        is_in_buffer = None

        if self._return_overlap_mask:
            is_in_overlap = cast(npt.NDArray, (np.abs(xy) >= overlap_radius).any(axis=-1))

        if self._buffer_width > 0:
            is_in_buffer = cast(npt.NDArray, (np.abs(xy) > self._query_radius).any(axis=-1))

        return point_cloud, is_in_center, is_in_overlap, is_in_buffer

    def _create_model_input_dict(  # pylint: disable=too-many-locals, too-many-branches, too-many-positional-arguments
        self,
        point_cloud: PointCloud,
        query_point: npt.NDArray,
        is_in_center: npt.NDArray,
        is_in_overlap: Optional[npt.NDArray],
        is_in_buffer: Optional[npt.NDArray],
        mask: npt.NDArray,
        *,
        instance_sizes: Optional[Dict[int, int]] = None,
    ) -> Dict[str, Union[str, npt.NDArray, Dict[int, float]]]:
        r"""
        Creates and returns the final model input dictionary from the given data, whose structure is as described in
        :code:`self.__getitem__`.

        Args:
            point_cloud: Point cloud from which to create the model input tile.
            query_point: The center point of the model input tile.
            is_in_center: Boolean mask to indicate which points lie in the center region of the tile.
            is_in_overlap: Boolean mask to indicate which points lie in regions that overlap with neighboring tiles.
            is_in_buffer: Boolean mask to indicate which points lie in the buffer region of the tile.
            mask: Boolean mask to indicate the points and their data to be included in the model input tile. If
                :code:`self._return_not_selected_points` is :code:`True`, the inverse of this mask is included
                separately in the model input tile.
            instance_sizes: Dictionary mapping each target instance ID to the total number of points belonging to that
                instance. If not :code:`None`, this dictionary is used to compute the ratio of points included in
                the current point cloud tile for each instance and added to the output dictionary (key
                :code:`"instance_size_ratios"`).

        Shape:
            - :code:`mask`: :math:`(N)`
            - :code:`is_in_center`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
        """
        query_point = query_point.reshape(1, -1).astype(np.float32)

        # Tiles without model input points outside their buffer are returned as empty tiles and are skipped by the data
        # loader. Such tiles can occur because the voxel grid used for downsampling is not aligned with the tile
        # boundaries. With the current implementation of the PanopticSegmentationLoader, such cases should only occur in
        # training, since, during inference, query points are only created for tiles with model input points in their
        # center
        non_buffer_mask = mask if is_in_buffer is None else mask[~is_in_buffer]
        is_empty_tile = non_buffer_mask.sum() == 0

        if is_empty_tile:
            empty_tile: Dict[str, Union[str, npt.NDArray, Dict[int, float]]] = {
                "points": np.empty((0, 3), dtype=np.float32),
                "tile_center": query_point,
                "indices": np.empty((0,), dtype=np.int64),
                "downsampled_indices": np.empty((0,), dtype=np.int64),
            }
            return empty_tile

        tile: Dict[str, Union[str, npt.NDArray, Dict[int, float]]] = {
            "dataset_id": self.dataset_id,
            "tile_center": query_point,
        }

        if instance_sizes is not None:
            instance_size_ratios = {}

            for instance_id, total_instance_size in instance_sizes.items():
                tile_instance_size = (point_cloud[self._instance_segmentation_target_column] == instance_id).sum()
                instance_size_ratios[int(instance_id)] = float(tile_instance_size / total_instance_size)
            tile["instance_size_ratios"] = instance_size_ratios

        data_to_return = [["", point_cloud[mask], is_in_center[mask], None, None]]

        if self._return_not_selected_points:
            data_to_return.append(["_not_selected", point_cloud[~mask], is_in_center[~mask], None, None])

        if is_in_overlap is not None:
            data_to_return[0][-2] = is_in_overlap[mask]
            if self._return_not_selected_points:
                data_to_return[1][-2] = is_in_overlap[~mask]

        if is_in_buffer is not None:
            data_to_return[0][-1] = is_in_buffer[mask]
            if self._return_not_selected_points:
                data_to_return[1][-1] = is_in_buffer[~mask]

        for suffix, _point_cloud, _is_in_center, _is_in_overlap, _is_in_buffer in data_to_return:

            tile[f"points{suffix}"] = _point_cloud[self._columns].to_numpy(dtype=np.float32)
            tile[f"indices{suffix}"] = _point_cloud["point_indices"].to_numpy(dtype=np.int64)
            tile[f"downsampled_indices{suffix}"] = _point_cloud["downsampled_point_indices"].to_numpy(dtype=np.int64)
            tile[f"is_in_center{suffix}"] = _is_in_center
            if _is_in_overlap is not None:
                tile[f"is_in_overlap{suffix}"] = _is_in_overlap
            if _is_in_buffer is not None:
                tile[f"is_in_buffer{suffix}"] = _is_in_buffer

            for column in self._extra_columns:
                tile[f"{column}{suffix}"] = _point_cloud[column].to_numpy()

            if self._task in ["semantic_segmentation", "panoptic_segmentation"] and self._stage != "predict":
                labels = _point_cloud[self._semantic_segmentation_target_column].to_numpy(dtype=np.int64)
                tile[f"semantic_segmentation_target{suffix}"] = labels

            if self._task in ["instance_segmentation", "panoptic_segmentation"] and self._stage != "predict":
                instance_ids = _point_cloud[self._instance_segmentation_target_column].to_numpy(dtype=np.int64)
                tile[f"instance_segmentation_target{suffix}"] = instance_ids

                if suffix == "":
                    if self._return_instance_offsets:
                        offsets = self._compute_instance_offsets(cast(PointCloud, _point_cloud), instance_ids)
                        tile["instance_segmentation_offset_target"] = offsets

        return tile

    def __len__(self) -> int:
        """
        Returns the number of points contained in the dataset.
        """

        return self._point_cloud_len

    def load_tiles(self):
        """
        Loads all point cloud tiles from disk into memory, if not already loaded.
        """

        if len(self._tiles) > 0:
            return
        with h5py.File(self._tiles_path, "r") as h5file:
            tile_points = h5file["tile_points"][:]

        for tile_idx, (start_idx, end_idx) in self._tile_row_ranges.items():
            tile_identifier = self._point_cloud_identifier("tile", tile_idx)
            self._tiles[tile_idx] = PointCloud.from_structured_array(
                tile_points[start_idx:end_idx], identifier=tile_identifier
            )

    def unload_tiles(self):
        """
        Removes all point cloud tiles from memory, if any.
        """

        self._tiles.clear()
        self._close_tile_cache_file()

    def __del__(self):
        """
        Closes open HDF5 handle for the tile cache file when the dataset object is garbage-collected.
        """

        self._close_tile_cache_file()

    def instance_data(self) -> Tuple[Optional[npt.NDArray], Optional[npt.NDArray], Optional[npt.NDArray]]:
        r"""
        Returns a tuple of the origins, shapes, and sizes of all of the point cloud's instances, if :code:`task` is
        :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"` and :code:`stage` is :code:`"train"` and any
        instances are present. Otherwise, a tuple of :code:`None` is returned. As explained in the constructor argument
        :code:`min_instance_proportion_per_tile`, some border tiles may be excluded from the computation of the origins
        and shapes, so the values may slightly differ from those computed from all points of an instance. The returned
        instance sizes including all points of an instance (i.e., border tiles are included).

        Returns: A tuple with the following elements:
            - :code:`instance_origins`: 2D center and minimum z-coordinate of each instance.
            - :code:`instance_shapes`: Width (maximum distance of any point to the instance's 2D center) and height
              (maximum extent along z-coordinates), which make the shape invariant to rotations around the z-axis.
            - :code:`instance_sizes`: Total number of points belonging to each instance.

        Shape:
            - Output:
                - :code:`instance_origins`: :math:`(I, 3)`,
                - :code:`instance_shapes`: :math:`(I, 2)`,
                - :code:`instance_sizes`: :math:`(I)`

              | where
              |
              | :math:`I` = number of instances
        """
        return self._instance_origins, self._instance_shapes, self._instance_sizes

    def get_instances_by_id(self, instance_ids: npt.NDArray) -> List[PointCloud]:
        r"""
        Loads and returns the requested instances of the point cloud. As explained in the constructor argument
        :code:`min_instance_proportion_per_tile`, the returned instances might differ from the actual instances since
        some border tiles may be excluded. Note that instance information is only available if :code:`task` is
        :code:`"panoptic_segmentation"` or :code:`"instance_segmentation"` and :code:`stage` != :code:`"predict"`.

        Args:
            instance_ids: The IDs of the requested instances.

        Returns:
            A list of point clouds, each representing a requested instance. Each point cloud's identifier includes the
            respective instance ID.

        Raises:
            IndexError: If any ID of :code:`instance_ids` is out of the valid range [0, :code:`num_instances`).]
            ValueError:
                | If the dataset does not contain instance information, i.e., if :code:`task` is not
                  :code:`"panoptic_segmentation"` or :code:`"instance_segmentation"` or :code:`stage` is
                  :code:`"predict"`, or if all instance IDs are equal to :code:`invalid_instance_id`.
                | If the :code:`instance_ids` array is not one-dimensionsal or if it's empty.

        Shape:
            - :code:`instance_ids`: :math:`(I)`

              | where
              |
              | :math:`I` = number of requested instances
        """

        if self._instance_shapes is None:
            raise ValueError("No instances could be found in the dataset.")

        if instance_ids.ndim != 1 or len(instance_ids) == 0:
            raise ValueError("Instance IDs array must have exactly one dimension and contain at least one element.")

        if not np.all(
            (instance_ids >= self._start_instance_id)
            & (instance_ids < self._start_instance_id + len(self._instance_shapes))
        ):
            raise IndexError(
                f"All instance IDs must lie in the range [{self._start_instance_id}, "
                + f"{self._start_instance_id + len(self._instance_shapes) - 1}]."
            )

        tile_indices_to_load: List[Tuple[int, int]] = []
        for instance_id in instance_ids:
            tile_indices_to_load.extend(self._instance_tiles[instance_id - self._start_instance_id])
        tiles = self._get_tiles_by_index(tile_indices_to_load)

        instances = [
            PointCloud(
                tiles[tiles[self._instance_segmentation_target_column] == instance_id],
                identifier=self._point_cloud_identifier("instance", int(instance_id)),
            )
            for instance_id in instance_ids
        ]
        return instances

    def set_generator(self, generator: Optional[np.random.Generator] = None) -> None:
        """
        Sets a new numpy generator for the dataset object and, where applicable, propagates it to the
        :code:`self.tree_mixer` and :code:`self._transforms` objects.

        Args:
            generator: A numpy generator used for data shuffling and augmentation. If not specified, a default one will
                be set.
        """

        self._generator = generator if generator is not None else np.random.default_rng()
        if self._transforms is not None:
            for transform in self._transforms:
                if hasattr(transform, "generator"):
                    transform.generator = self._generator
        if self.tree_mixer is not None:
            self.tree_mixer.generator = self._generator
