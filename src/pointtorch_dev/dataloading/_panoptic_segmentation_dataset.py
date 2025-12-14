"""PyTorch dataset for panoptic segmentation tasks."""

__all__ = ["PanopticSegmentationDataset"]

import hashlib
import math
from pathlib import Path
from typing import Callable, cast, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas
from torch.utils.data import Dataset
from tqdm import tqdm

from pointtorch import PointCloud
from pointtorch_dev.operations.numpy import circles_intersect_rectangles, tile_point_cloud
from pointtorch_dev.transforms import RandomRotate


class PanopticSegmentationDataset(Dataset):  # pylint: disable=too-many-instance-attributes
    r"""
    PyTorch dataset for panoptic segmentation tasks. The dataset divides a given point cloud into tiles whose width is
    :code:`tile_width` in x- and y-direction and whose extent in z-direction is not limited. An additional buffer region
    of width :code:`buffer_width` is added in x- and y-direction. Depending on the specified segmentation task, ground
    truth labels for semantic segmentation, instance segmentation, or both can be returned by the dataset.

    Args:
        point_cloud: The point cloud which the dataset should represent.
        task: Task for which the dataset is to be used: `"panoptic_segmentation"` | `"semantic_segmentation"` |
            `"instance_segmentation"`.
        tile_width: Width of the tiles to be output by the dataset.
        buffer_width: Width of the buffer region to add to each tile.
        stage: Which stage of the model pipeline this dataset is to be used for: :code:`"train"` | :code:`"val"` |
            :code:`"test"` | :code:`"predict"`. For all stages other than :code:`"predict"`, every point cloud must
            contain ground truth labels depending on :code:`task`. Data shuffling and data augmentation is applied if
            :code:`stage` == :code:`"train"`.
        cache_dir: Path of a directory to be used for caching internal files.
        columns: Names of the point cloud columns to be provided in the `points` entries of the tiles. Defaults to
            :code:`None`, which means that only the xyz-coordinates are provided.
        extra_columns: Names of point cloud columns to be provided as separate entries in the tiles. This should be used
            for features that are not used as model input. Defaults to :code:`None`.
        generator: Numpy random generator to be used for data shuffling. Defaults to :code:`None`, which means that the
            default numpy random generator is used.
        get_instance_center: Callable that computes an instance center from a set of points of a given instance. The
            instance centers are used to compute the offset vectors to be predicted by a deep learning model.
        id_to_class: A dictionary mapping the numerical ID of each semantic class to a string representation. Must be
            given, if semantic class distribution should be computed. Defaults to :code:`None`.
        in_memory: Whether the internal point cloud tiles should be loaded into memory immediately in addition to being
            written to disk. If :code:`False`, can afterwards still be loaded into memory via :code:`load_tiles` method.
            Defaults to :code:`False`.
        instance_segmentation_target_column: Name of the point cloud column containing the ground truth instance IDs for
            instance segmentation. Defaults to `"instance_id"`.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        mask_column: Name of a point cloud column to be used as a mask for selecting the model input points. If
            specified, the column must contain a boolean mask. Defaults to :code:`None`, which means that no point
            masking is applied.
        max_points_per_tile: Maximum number of points that should be contained in a tile. If a tile contains more
            points, `max_points_per_tile` points are randomly sampled from it. Defaults to `None`, which means that all
            points are kept.
        overwrite_cache: Whether cached files should be ignored and overwritten. Defaults to `False`.
        return_not_selected_points: Whether points not selected as model input should be included in the tiles. Defaults
            to :code:`None`, which means that points not selected as input are included in the tiles only when
            :code:`stage` is not :code:`"train"`.
        semantic_segmentation_target_column: Name of the point cloud column containing the ground truth class IDs for
            semantic segmentation. Defaults to `"classification"`.
        transforms: List of callables each applying a transformation to a given point cloud tile. Defaults to
            :code:`None`, which means that no transformations are applied.

    Raises:
        ValueError:
            | If :code:`mask_column` is specified, but not present in :code:`point_cloud`.
            | If :code:`train` is :code:`True`, but the necessary labels are not present in :code:`point_cloud`
              (:code:`instance_segmentation_target_column`, :code:`semantic_segmentation_target_column`) depending on
              :code:`task`.

    Attributes:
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
        task: Literal[
            "panoptic_segmentation", "semantic_segmentation", "instance_segmentation", "unsupervised_pretraining"
        ],
        tile_width: float,
        buffer_width: float,
        stage: Literal["train", "val", "test", "predict"],
        cache_dir: Union[str, Path],
        *,
        columns: Optional[List[str]] = None,
        extra_columns: Optional[List[str]] = None,
        generator: Optional[np.random.Generator] = None,
        get_instance_center: Optional[Callable[[PointCloud], npt.NDArray]] = None,
        id_to_class: Optional[Dict[int, str]] = None,
        in_memory: bool = False,
        instance_segmentation_target_column: str = "instance_id",
        invalid_instance_id: int = -1,
        mask_column: Optional[str] = None,
        max_points_per_tile: Optional[int] = None,
        overwrite_cache: bool = False,
        return_not_selected_points: Optional[bool] = None,
        semantic_segmentation_target_column: str = "classification",
        transforms: Optional[List[Callable]] = None,
    ):

        self._task = task
        self._query_radius = tile_width / 2
        self._buffer_width = buffer_width
        self._stage = stage
        self._max_points_per_tile = max_points_per_tile

        self._check_for_missing_columns(
            point_cloud, semantic_segmentation_target_column, instance_segmentation_target_column, mask_column
        )

        self._mask_column = mask_column
        self._instance_segmentation_target_column = instance_segmentation_target_column
        self._invalid_instance_id = invalid_instance_id
        self._overwrite_cache = overwrite_cache
        self._get_instance_center = get_instance_center
        if return_not_selected_points is not None:
            self._return_not_selected_points = return_not_selected_points
        else:
            self._return_not_selected_points = stage != "train"
        self._semantic_segmentation_target_column = semantic_segmentation_target_column
        self._transforms = transforms

        self._generator: Optional[np.random.Generator] = None
        self.set_generator(generator)

        self._columns = ["x", "y", "z"]
        if columns is not None:
            columns = [column for column in columns if column not in ["x", "y", "z"]]
            self._columns.extend(columns)
        self._extra_columns = [] if extra_columns is None else extra_columns

        self._class_distribution: Optional[npt.NDArray] = None
        if self._semantic_segmentation_target_column in point_cloud.columns and id_to_class is not None:
            num_classes = len(id_to_class)
            self._class_distribution = np.bincount(
                point_cloud[self._semantic_segmentation_target_column],
                minlength=num_classes,
            ).astype(np.int64)

        self._point_cloud_len = len(point_cloud)
        self._point_cloud_id = str(point_cloud.identifier) if point_cloud.identifier is not None else ""

        tiles_dir = Path(cache_dir) / "tiles"
        tiles_dir.mkdir(parents=True, exist_ok=True)
        point_cloud_hash = self._hash_point_cloud(point_cloud)
        self._tiles_path = (
            tiles_dir / f"{point_cloud_hash}{'_' if len(self._point_cloud_id) > 0 else ''}"
            f"{self._point_cloud_id.replace('/', '_')}.h5"
        )

        self._tile_width_files = tile_width
        self._buffer_width_files = buffer_width if stage != "train" else 0.0
        self.tile_origin = point_cloud.xyz()[:, :2].min(axis=0)
        self._tiles: Dict[Tuple[int, int], PointCloud] = {}

        self._tile_point_cloud(point_cloud, in_memory, overwrite_cache)
        del point_cloud  # only keep tiles (potentially in memory), not full point cloud

    def _check_for_missing_columns(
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
                    on :code:`task`.
                  | If :code:`mask_column` is specified, but not present in the given point cloud's columns.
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

        if mask_column is not None and mask_column not in point_cloud.columns:
            raise ValueError(f"Point cloud '{pc_id}' does not contain the 'mask_column'.")

    @staticmethod
    def _hash_point_cloud(point_cloud: PointCloud) -> str:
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
        ]

        return hashlib.md5("".join(point_cloud_properties).encode("utf-8")).hexdigest()[:20]

    def _tile_identifier(self, tile_key: Tuple[int, int]) -> str:
        """
        Creates a unique identifier for a given point cloud tile.

        Args:
            tile_key: Key of the point cloud tile, representing its two-dimensional grid position.

        Returns:
            Unique identifier of the given point cloud tile.
        """
        return f"{self._point_cloud_id}{'_' if len(self._point_cloud_id) > 0 else ''}tile_{tile_key[0]}_{tile_key[1]}"

    def load_tiles(self) -> None:
        """
        Loads all point cloud tiles from disk into memory, if not already loaded.
        """

        if len(self._tiles) > 0:
            return
        with pandas.HDFStore(self._tiles_path, "r") as hdf_store:
            for key in hdf_store.keys():
                if key.startswith("/tile_"):
                    key = key.removeprefix("/")
                    tile_idx = [int(idx) for idx in key.removeprefix("tile_").split("_")]
                    tuple_key = (tile_idx[0], tile_idx[1])
                    tile_id = self._tile_identifier(tuple_key)
                    self._tiles[tuple_key] = PointCloud(hdf_store.get(key), identifier=tile_id)

    def unload_tiles(self) -> None:
        """
        Removes all point cloud tiles from memory, if any.
        """

        self._tiles.clear()

    def _tile_point_cloud(  # pylint: disable=too-many-locals
        self, point_cloud: PointCloud, in_memory: bool, overwrite_cache: bool
    ) -> None:
        """
        Tiles a point cloud, if not already done so or if overwriting the cache, and writes the tiles to disk.
        If :code:`in_memory` (constructor argument) is :code:`True`, also loads all tiles into memory.

        Args:
            point_cloud: Point cloud to be tiled or whose tiles to load.
            in_memory: Whether the tiles should be kept in or loaded into memory.
            overwrite_cache: Whether already cached tiles on disk should be ignored and overwritten.
        """

        # handle case of non-existing or wrongly formatted tiles file
        try:
            tiles_are_complete = pandas.read_hdf(self._tiles_path, key="complete")["complete"].iloc[0]
        except Exception:  # pylint: disable=broad-except
            tiles_are_complete = False

        if not tiles_are_complete or overwrite_cache:
            unique_tile_indices, point_indices_per_tile, _ = tile_point_cloud(
                points=point_cloud.xyz(),
                tile_width=self._tile_width_files,
                buffer_width=self._buffer_width_files,
                dim=2,
                point_origin=self.tile_origin,
            )

            with pandas.HDFStore(self._tiles_path, "w") as hdf_store:
                hdf_kwargs = {"format": "fixed", "data_columns": False, "index": False}
                hdf_store.put(
                    "complete", pandas.DataFrame({"complete": [False]}), **hdf_kwargs  # type: ignore[arg-type]
                )
                desc = f"Tiling point cloud{f' {self._point_cloud_id}' if len(self._point_cloud_id) > 0 else ''}..."
                for tile_idx, point_indices in tqdm(zip(unique_tile_indices, point_indices_per_tile), desc=desc):
                    tile = cast(PointCloud, point_cloud.iloc[point_indices].copy())
                    tile["point_indices"] = point_indices
                    tile.identifier = self._tile_identifier(tuple(tile_idx))
                    if in_memory:
                        self._tiles[tuple(tile_idx)] = tile
                    hdf_store.put(
                        f"tile_{int(tile_idx[0])}_{int(tile_idx[1])}", tile, **hdf_kwargs  # type: ignore[arg-type]
                    )
                hdf_store.put(
                    "complete", pandas.DataFrame({"complete": [True]}), **hdf_kwargs  # type: ignore[arg-type]
                )
        elif in_memory:
            self.load_tiles()

    def _fetch_tiles(self, query_point: npt.NDArray) -> PointCloud:  # pylint: disable=too-many-locals
        r"""
        Fetches all point cloud tiles (from disk or memory), which are within reach of the specified query point w.r.t.
        :code:`self._query_radius`and :code:`self._buffer_width`. The result also depends on whether the train mode
        is activated or deactivated.

        Args:
            query_point: The center point of the model input tile, which is used to search for all neighbor tiles.

        Returns:
            A point cloud representing all tiles within reach of the query point, or an empty point cloud in case no
            tile is within reach.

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
            tile_widths = np.full((len(tile_starts), 2), self._tile_width_files, dtype=np.float32)
            intersects = circles_intersect_rectangles(
                np.expand_dims(query_point, 0), np.expand_dims(search_radius, 0), tile_starts, tile_widths
            )
            tile_indices_to_load = tile_idx + offsets[intersects.reshape(-1)]
        else:
            # no max_offset needed in this case, since non-training tiles contain full buffer
            offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
            offsets = np.unique(offsets * ((query_point - tile_center) != 0), axis=0)
            offsets = offsets * np.where((query_point - tile_center) < 0, -1, 1)
            tile_indices_to_load = tile_idx + offsets

        tiles = []
        if len(self._tiles) > 0:
            for tile_idx in tile_indices_to_load:
                if tuple(tile_idx) in self._tiles:
                    tiles.append(self._tiles[tuple(tile_idx)])
        else:
            with pandas.HDFStore(self._tiles_path, "r") as hdf_store:
                for tile_idx in tile_indices_to_load:
                    key = f"tile_{int(tile_idx[0])}_{int(tile_idx[1])}"
                    if key in hdf_store:
                        tiles.append(PointCloud(hdf_store.get(key), identifier=self._tile_identifier(tuple(tile_idx))))

        if len(tiles) == 0:
            return PointCloud({"x": [], "y": [], "z": []})
        concat_tiles = pandas.concat(tiles)
        if self._stage != "train":  # beware duplicate points due to applied buffer
            concat_tiles = concat_tiles.drop_duplicates(subset=["point_indices"], ignore_index=True)
        return PointCloud(concat_tiles)

    def __getitem__(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self, query_point: npt.NDArray
    ) -> Dict[str, Union[str, npt.NDArray]]:
        r"""
        Retrieves a tile with a certain center point, specified by its coordinates, and returns the information about
        all points contained in that tile.

        Args:
            query_point: The center coordinates of the tile to be returned.

        Returns: A dictionary representing the tile. The dictionary has the following keys:
            - :code:`"points"`: Coordinates and features of the points in the tile, :code:`max_points_per_tile` points
              are kept at maximum.
            - :code:`"indices"`: Indices of the points in the tile with respect to the entire point cloud.
            - :code:`"points_not_selected"`: Coordinates and features of points in the tile that were discarded because
              the number of points in the tile is greater than :code:`max_points_per_tile` or they were masked by
              :code:`mask_column`.
            - :code:`"indices_not_selected"`: Indices of points in the tile that were discarded because the number of
              points in the tile is greater than :code:`max_points_per_tile`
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
              :math:`[-1, -1, -1]`. The key is only provided if :code:`task` is :code:`"instance_segmentation"` or
              :code:`"panoptic_segmentation"` and :code:`stage` != :code:`"predict"`.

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

        tiles = self._fetch_tiles(query_point)

        tiles[["x", "y"]] = tiles.xyz()[:, :2] - query_point

        tiles_copy = tiles
        if self._stage == "train":
            rotation = RandomRotate(self._generator)
            tiles_copy = rotation(tiles)

        is_in_tile = cast(
            npt.NDArray, (np.abs(tiles_copy.xyz()[:, :2]) <= self._query_radius + self._buffer_width).all(axis=-1)
        )
        is_in_center = cast(npt.NDArray, (np.abs(tiles_copy.xyz()[:, :2]) <= self._query_radius).all(axis=-1))

        points = cast(PointCloud, tiles.loc[is_in_tile])
        is_in_center = is_in_center[is_in_tile]

        points[["x", "y"]] = points.xyz()[:, :2] + query_point

        if self._stage == "train":
            permutation = self._generator.permutation(len(points))  # type: ignore[union-attr]
            points = cast(PointCloud, points.iloc[permutation])
            is_in_center = is_in_center[permutation]

        if self._mask_column is not None:
            mask = points[self._mask_column].to_numpy(dtype=bool)
        else:
            mask = np.ones(len(points), dtype=bool)

        if len(points) > 0 and self._transforms is not None:
            for transform in self._transforms:
                points = transform(points)

        if self._max_points_per_tile is not None and mask.sum() > self._max_points_per_tile:
            is_in_center_masked = is_in_center[mask]
            center_points_to_draw = math.ceil(
                self._max_points_per_tile * is_in_center_masked.sum() / len(is_in_center_masked)
            )
            buffer_points_to_draw = max(self._max_points_per_tile - center_points_to_draw, 0)

            center_mask = np.logical_and(is_in_center, mask)
            center_draw_mask = np.ones(center_mask.sum(), dtype=bool)
            center_draw_mask[center_points_to_draw:] = False
            mask[center_mask] = center_draw_mask

            buffer_mask = np.logical_and(~is_in_center, mask)
            buffer_draw_mask = np.ones(buffer_mask.sum(), dtype=bool)
            buffer_draw_mask[buffer_points_to_draw:] = False
            mask[buffer_mask] = buffer_draw_mask

        if mask[is_in_center].sum() == 0:
            empty_tile: Dict[str, Union[str, npt.NDArray]] = {
                "points": np.empty((0, 3), dtype=np.float32),
                "indices": np.empty((0, 3), dtype=np.int64),
            }
            return empty_tile

        tile: Dict[str, Union[str, npt.NDArray]] = {"dataset_id": self._point_cloud_id}

        data_to_return = [("", points[mask], is_in_center[mask])]

        if self._return_not_selected_points:
            data_to_return.append(("_not_selected", points[~mask], is_in_center[~mask]))

        for suffix, _points, _is_in_center in data_to_return:

            tile[f"points{suffix}"] = _points[self._columns].to_numpy(dtype=np.float32)
            tile[f"indices{suffix}"] = _points["point_indices"].to_numpy(dtype=np.int64)
            tile[f"is_in_center{suffix}"] = _is_in_center

            for column in self._extra_columns:
                tile[f"{column}{suffix}"] = _points[column].to_numpy()

            if self._stage != "predict" and self._task in ["semantic_segmentation", "panoptic_segmentation"]:
                labels = _points[self._semantic_segmentation_target_column].to_numpy(dtype=np.int64)
                tile[f"semantic_segmentation_target{suffix}"] = labels

            if self._stage != "predict" and self._task in ["instance_segmentation", "panoptic_segmentation"]:
                instance_ids = _points[self._instance_segmentation_target_column].to_numpy(dtype=np.int64)
                tile[f"instance_segmentation_target{suffix}"] = instance_ids

                if suffix == "":
                    offsets = self._compute_instance_offsets(cast(PointCloud, _points), instance_ids)
                    tile["instance_segmentation_offset_target"] = offsets

        return tile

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
        unique_instance_ids = unique_instance_ids[unique_instance_ids != self._invalid_instance_id]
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

    def __len__(self) -> int:
        """
        Returns the number of points contained in the dataset.
        """

        return self._point_cloud_len

    def semantic_class_distribution(self) -> Optional[npt.NDArray]:
        r"""
        Returns the point cloud's frequency distribution of semantic classes, if classes are present, else
        returns :code:`None`.

        Shape:
            - Output: :math:`(C)`

              | where
              |
              | :math:`C` = number of classes
        """

        return self._class_distribution

    def set_generator(self, generator: Optional[np.random.Generator] = None) -> None:
        """
        Sets a new numpy generator for the dataset object and, where applicable, propagates it to the objects of
        :code:`self._transforms`.

        Args:
            generator: A numpy generator used for data shuffling and augmentation. If not specified, a default one will
                be set.
        """

        self._generator = generator if generator is not None else np.random.default_rng()
        if self._transforms is not None:
            for transform in self._transforms:
                if hasattr(transform, "generator"):
                    transform.generator = self._generator
