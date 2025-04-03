"""PyTorch dataset for panoptic segmentation tasks."""

__all__ = ["PanopticSegmentationDataset"]

import hashlib
import math
import os
from pathlib import Path
import pickle
from typing import Callable, Dict, List, Literal, Optional, Union
import numpy

from scipy.spatial import KDTree
from torch.utils.data import Dataset

from pointtorch import PointCloud
from pointtorch_dev.transforms import RandomRotate


class PanopticSegmentationDataset(Dataset):  # pylint: disable=too-many-instance-attributes
    """
    PyTorch dataset for panoptic segmentation tasks. The dataset divides a given point cloud into tiles whose width is
    :code:`tile_width` in x- and y-direction and whose extent in z-direction is not limited. An additional buffer region
    of width :code:`buffer_width` is added in x- and y-direction. Depending on the specified segmentation task, ground
    truth labels for semantic segmentation, instance segmentation, or both can be returned by the dataset.

    Args:
        task: Task for which the dataset is to be used: `"panoptic_segmentation"` | `"semantic_segmentation"` |
            `"instance_segmentation"`.
        tile_width: Width of the tiles to be output by the dataset.
        buffer_width: Width of the buffer region to add to each tile.
        train: Whether the dataset is to be used for training and testing. If the dataset is used for training, it must
            contain ground truth labels for the selected task. During training, the tiles of the dataset are randomly
            rotated.
        cache_dir: Path of a directory to be used for caching intermediate files.
        columns: Names of the point cloud columns to be provided in the `points` entries of the tiles. Defaults to
            :code:`None`, which means that only the xyz-coordinates are provided.
        extra_columns: Names of point cloud columns to be provided as separate entries in the tiles. This should be used
            for features that are not used as model input. Defaults to :code:`None`.
        generator: Numpy random generator to be used for data shuffling. Defaults to :code:`None`, which means that the
            default numpy random generator is used.
        get_instance_center: Callable that computes an instance center from a set of points of a given instance. The
            instance centers are used to compute the offset vectors to be predicted by a deep learning model.
        mask_column: Name of a point cloud column to be used as a mask for selecting the model input points. If
            specified, the column must contain a boolean mask. Defaults to :code:`None`.
        max_points_per_tile: Maximum number of points that should be contained in a tile. If a tile contains more
            points, `max_points_per_tile` points are randomly sampled from it. Defaults to `None`, which means that all
            points are kept.
        instance_segmentation_target_column: Name of the point cloud column containing the ground truth instance IDs for
            instance segmentation. Defaults to `"instance_id"`.
        overwrite_cache: Whether cached files should be ignored and overwritten. Defaults to `False`.
        return_not_selected_points: Whether points not selected as model input should be included in the tiles. Defaults
            to :code:`None`, which means that points not selected as input are included in the tiles only when
            :code:`train` is :code:`False`.
        semantic_segmentation_target_column: Name of the point cloud column containing the ground truth class IDs for
            semantic segmentation. Defaults to `"classification"`.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.

    Attributes:
        point_cloud: The point cloud represented by the dataset.
        generator: Random generator used for data shuffling.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals, too-many-positional-arguments
        self,
        point_cloud: PointCloud,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        tile_width: float,
        buffer_width: float,
        train: bool,
        *,
        cache_dir: Optional[Union[str, Path]] = None,
        columns: Optional[List[str]] = None,
        extra_columns: Optional[List[str]] = None,
        generator: Optional[numpy.random.Generator] = None,
        get_instance_center: Optional[Callable[[PointCloud], numpy.ndarray]] = None,
        mask_column: Optional[str] = None,
        max_points_per_tile: Optional[int] = None,
        instance_segmentation_target_column: str = "instance_id",
        overwrite_cache: bool = False,
        return_not_selected_points: Optional[bool] = None,
        semantic_segmentation_target_column: str = "classification",
        transforms: Optional[List[Callable]] = None,
        invalid_instance_id: int = -1,
    ):

        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
        self.point_cloud = point_cloud
        self._kd_tree = self._create_or_load_kd_tree(cache_dir=cache_dir, overwrite_cache=overwrite_cache)
        self._task = task
        self._buffer_width = buffer_width
        self._query_radius = tile_width / 2
        self._train = train
        self.generator = generator if generator is not None else numpy.random.default_rng()
        self._max_points_per_tile = max_points_per_tile

        if mask_column is not None and mask_column not in self.point_cloud:
            raise ValueError(
                "'mask_column' is not None but the specified column name is not included in the point cloud."
            )

        self._mask_column = mask_column
        self._instance_segmentation_target_column = instance_segmentation_target_column
        if return_not_selected_points is not None:
            self._return_not_selected_points = return_not_selected_points
        else:
            self._return_not_selected_points = not train
        self._semantic_segmentation_target_column = semantic_segmentation_target_column
        self._transforms = transforms

        self._columns = ["x", "y", "z"]
        if columns is not None:
            columns = [column for column in columns if column not in ["x", "y", "z"]]
            self._columns.extend(columns)
        self._extra_columns = [] if extra_columns is None else extra_columns

        self._is_labeled = False

        if self._task == "panoptic_segmentation":
            self._is_labeled = (
                self._semantic_segmentation_target_column in point_cloud.columns
                and self._instance_segmentation_target_column in self.point_cloud.columns
            )
        elif self._task == "semantic_segmentation":
            self._is_labeled = self._semantic_segmentation_target_column in point_cloud.columns
        elif self._task == "instance_segmentation":
            self._is_labeled = self._instance_segmentation_target_column in point_cloud.columns

        if train and not self._is_labeled:
            raise ValueError("A dataset used for training must contain ground-truth labels.")

        if self._task in ["instance_segmentation", "panoptic_segmentation"]:
            self._prepare_instance_segmentation_labels(
                get_instance_center=get_instance_center, invalid_instance_id=invalid_instance_id
            )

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

    def _create_or_load_kd_tree(
        self, cache_dir: Optional[Union[str, Path]] = None, overwrite_cache: bool = False
    ) -> KDTree:
        """
        Builds a K-D tree from the point cloud represented by this dataset if it is not already cached in
        :code:`cache_dir` or :code:`overwrite_cache` is :code:`True`. Otherwise, the K-D tree is loaded from cache.

        Args:
            cache_dir: Path of a directory to be used for caching intermediate files.
            overwrite_cache: Whether cached files should be ignored and overwritten. Defaults to `False`.

        Returns:
            K-D tree build from the point cloud represented by this dataset.
        """

        loaded_cached_kdtree = False
        if cache_dir is not None:
            cache_dir = Path(cache_dir) if isinstance(cache_dir, str) else cache_dir
            kd_tree_cache_path = cache_dir / f"{self._hash_point_cloud(self.point_cloud)}.pickle"
            if kd_tree_cache_path.exists() and not overwrite_cache:
                with open(kd_tree_cache_path, "rb") as file:
                    kd_tree = pickle.load(file)
                loaded_cached_kdtree = True
        if not loaded_cached_kdtree:
            kd_tree = KDTree(self.point_cloud.xyz()[:, :2])
            if cache_dir is not None:
                with open(kd_tree_cache_path, "wb") as file:
                    pickle.dump(kd_tree, file)

        return kd_tree

    def _prepare_instance_segmentation_labels(
        self,
        get_instance_center: Optional[Callable[[PointCloud], numpy.ndarray]] = None,
        invalid_instance_id: int = -1,
    ) -> None:
        """
        Remaps the instance IDs to a continuous range and computes the center point of each instance.

        Args:
            get_instance_center: Callable that computes an instance center from a set of points of a given instance. The
                instance centers are used to compute the offset vectors to be predicted by a deep learning model.
            invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        """

        self._remapped_instance_ids = numpy.full(len(self.point_cloud), fill_value=-1, dtype=numpy.int64)
        unique_instance_ids = numpy.unique(self.point_cloud[self._instance_segmentation_target_column])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != invalid_instance_id]
        self._instance_centers = numpy.zeros((len(unique_instance_ids), 3), dtype=numpy.float64)
        for idx, instance_id in enumerate(unique_instance_ids):
            instance_mask = self.point_cloud[self._instance_segmentation_target_column] == instance_id
            if self._mask_column is not None:
                instance_mask = numpy.logical_and(instance_mask, self.point_cloud[self._mask_column])
            instance_points = self.point_cloud.loc[instance_mask].copy()
            self._remapped_instance_ids[instance_mask] = idx
            if get_instance_center is None:
                self._instance_centers[idx] = instance_points.xyz().mean(axis=0)
            else:
                self._instance_centers[idx] = get_instance_center(instance_points)

    def __getitem__(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self, index_or_point: Union[int, numpy.ndarray]
    ) -> Dict[str, Union[str, numpy.ndarray]]:
        r"""
        Retrieves a tile with a certain center point and returns the information about all points contained in that
        tile. The tile center can either be specified as an index into the point cloud, specifying which point from the
        point cloud to use as tile center, or by providing the coordinate of the center point.

        Args:
            index_or_point: Either an index of a point in the dataset or the 2D or 3D coordinates of the center of the
                tile to be returned.

        Returns:
            Dictionary representing the tile. The dictionary has the following keys: `"points"`: coordinates and
            features of the points in the tile, :code:`max_points_per_tile` are kept at maximum, shape
            :math:`(N, 3 + D)` | `"indices"`: Indices of the points in the tile with respect to the entire point cloud,
            shape :math:`(N)` | `"not_selected_points"`: Coordinates and features of points in the tile that were
            discarded because the number of points in the tile is greater than :code:`max_points_per_tile`, shape
            :math:`(N', 3 + D)` | `"not_selected_indices"` indices of points in the tile that were
            discarded because the number of points in the tile is greater than :code:`max_points_per_tile`, shape
            :math:`(N')`. If :code:`task` is `"semantic_segmentation"` or `"panoptic_segmentation"`, the dictionary
            additionally contains the key `"semantic_segmentation_target"` containing the ground truth semantic class
            ID of each point, shape :math:`(N)`. If :code:`task` is `"instance_segmentation"` or
            `"panoptic_segmentation"`, the dictionary additionally contains the key `"instance_segmentation_target"`
            containing offset vectors between each point and the corresponing instance center, shape :math:`(N, 3)`. For
            points not assigned to any instance, the offset vector is set to :math:`[-1, -1, -1]`.

        Raises:
            ValueError: If the requested tile is empty, i.e., it does not contain any non-buffer points and
                :code:`self.train` is not :code:`True`. During training, empty tiles can occur, due to data
                augmentations and an empty dictionary is returned in this case.
        """

        if isinstance(index_or_point, int):
            point = self.point_cloud.iloc[index_or_point][["x", "y"]].to_numpy()
        else:
            if index_or_point.ndim != 1 or len(index_or_point) < 2:
                raise ValueError("Invalid shape for index_or_point.")

            point = index_or_point[:2]

        if self._train:
            tile_indices = numpy.array(
                self._kd_tree.query_ball_point(point, numpy.sqrt(2) * (self._query_radius + self._buffer_width), p=2)
            )
            rotation = RandomRotate(self.generator)
            points: PointCloud = self.point_cloud.iloc[tile_indices].copy()  # type: ignore[assignment]
            points[["x", "y"]] = points[["x", "y"]].to_numpy() - point
            points = rotation(points)
            tile_indices = tile_indices[
                (numpy.abs(points.xyz()[:, :2]) <= self._query_radius + self._buffer_width).all(axis=-1)
            ]
        else:
            tile_indices = numpy.array(
                self._kd_tree.query_ball_point(point, self._query_radius + self._buffer_width, p=numpy.inf)
            )

        if self._mask_column is not None:
            mask = self.point_cloud.iloc[tile_indices][self._mask_column].to_numpy(dtype=bool)
        else:
            mask = numpy.ones(len(tile_indices), dtype=bool)

        permutation = self.generator.permutation(len(tile_indices))
        tile_indices = tile_indices[permutation]
        mask = mask[permutation]

        points = self.point_cloud.iloc[tile_indices]  # type: ignore[assignment]
        is_in_center = (numpy.abs(points.xyz()[:, :2] - point) <= self._query_radius).all(axis=-1)

        if len(points) > 0 and self._transforms is not None:
            for transform in self._transforms:
                points = transform(points)

        if self._max_points_per_tile is not None and mask.sum() > self._max_points_per_tile:
            is_in_center_masked = is_in_center[mask]
            center_points_to_draw = math.ceil(
                self._max_points_per_tile * is_in_center_masked.sum() / len(is_in_center_masked)
            )
            buffer_points_to_draw = max(self._max_points_per_tile - center_points_to_draw, 0)

            center_mask = numpy.logical_and(is_in_center, mask)
            center_draw_mask = numpy.ones(center_mask.sum(), dtype=bool)
            center_draw_mask[center_points_to_draw:] = False
            mask[center_mask] = center_draw_mask

            buffer_mask = numpy.logical_and(~is_in_center, mask)
            buffer_draw_mask = numpy.ones(buffer_mask.sum(), dtype=bool)
            buffer_draw_mask[buffer_points_to_draw:] = False
            mask[buffer_mask] = buffer_draw_mask

        if mask[is_in_center].sum() == 0:
            empty_tile: Dict[str, Union[str, numpy.ndarray]] = {
                "points": numpy.empty((0, 3), dtype=numpy.float32),
                "indices": numpy.empty((0, 3), dtype=numpy.int64),
            }
            return empty_tile

        tile: Dict[str, Union[str, numpy.ndarray]] = {"dataset_id": str(self.point_cloud.identifier)}

        indices_to_return = [("", points[mask], tile_indices[mask], is_in_center[mask])]

        if self._return_not_selected_points:
            # for non-selected points, points from the buffer region are discarded since these points are not passed
            # through the model anyways

            indices_to_return.append(("_not_selected", points[~mask], tile_indices[~mask], is_in_center[~mask]))

        for suffix, points, indices, is_in_center in indices_to_return:  # type: ignore[assignment]
            if is_in_center is not None:
                tile[f"is_in_center{suffix}"] = is_in_center

            tile[f"points{suffix}"] = points[self._columns].to_numpy(dtype=numpy.float32)
            tile[f"indices{suffix}"] = numpy.array(indices, dtype=numpy.int64)

            for column in self._extra_columns:
                tile[f"{column}{suffix}"] = points[column].to_numpy()

            if self._task in ["semantic_segmentation", "panoptic_segmentation"]:
                labels = self.point_cloud.iloc[indices][self._semantic_segmentation_target_column].to_numpy(
                    dtype=numpy.int64
                )
                tile[f"semantic_segmentation_target{suffix}"] = labels
            if self._task in ["instance_segmentation", "panoptic_segmentation"]:
                instance_ids = self._remapped_instance_ids[indices].astype(numpy.int64)

                points = self.point_cloud.iloc[indices].xyz()
                offsets = self._instance_centers[instance_ids] - points
                offsets[instance_ids == -1] = -1
                tile[f"instance_segmentation_offset_target{suffix}"] = offsets.astype(numpy.float32)
                tile[f"instance_segmentation_target{suffix}"] = instance_ids

        return tile

    def __len__(self) -> int:
        """
        Returns the number of points contained in the dataset.
        """

        return len(self.point_cloud)
