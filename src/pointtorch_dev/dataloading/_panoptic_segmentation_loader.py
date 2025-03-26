"""Data loader with which several point cloud files can be loaded sequentially."""

__all__ = ["PanopticSegmentationLoader"]

from concurrent import futures
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import torch
import numpy

from pointtorch import PointCloud, read
from pointtorch_dev.transforms import RandomJitter, RandomRotate, RandomScale, RandomShift, TranslateToOrigin
from ._panoptic_segmentation_dataset import PanopticSegmentationDataset
from ._tile_sampler import TileSampler
from ._variable_point_cloud_loader import VariablePointCloudLoader


class PanopticSegmentationLoader:  # pylint: disable=too-many-instance-attributes, too-many-arguments, too-many-locals
    """
    Data loader with which several point cloud files can be loaded sequentially. A
    :code:`PanopticSegmentationDataset` is created for each point cloud and all tiles of the dataset are returned by
    the data loader. Once all tiles of a point cloud have been loaded, the next point cloud is loaded.

    Args:
        batch_size: Batch size.
        file_paths: Paths of the point cloud files to be loaded.
        task: Task for which the data loader is to be used: `"panoptic_segmentation"` | `"semantic_segmentation"` |
            `"instance_segmentation"`.
        tile_width: Width of the tiles to be output by the data loader.
        buffer_width: Width of the buffer region to add to each tile.
        train: Whether the data loader is to be used for training and testing. If the data loader is used for training,
            the point clouds must contain ground truth labels for the selected task. Data shuffling and data
            augmentation are activated when :code:`train` is set to :code:`True`.
        cache_dir: Path of a directory to be used for caching intermediate files.
        columns: Names of the point cloud columns to be provided in the tiles. Defaults to `None`, which means that
            only the xyz-coordinates are provided.
        extra_columns: Names of point cloud columns to be provided as separate entries in the tiles. This should be used
            for features that are not used as model input. Defaults to :code:`None`.
        id_to_class: Mapping from numeric semantic class IDs to class names. Defaults to :code:`None`. Must not be
            :code:`None` if :code:`task` is set to :code:`semantic_segmentation` or :code:`panoptic_segmentation`.
        instance_segmentation_target_column: Name of the point cloud column containing the ground truth instance IDs for
            instance segmentation. Defaults to `"instance_id"`.
        load_files_async: Whether the next point cloud file should be read from disk asynchronously while iterating over
            the current one. Enabling this option increases data loading speed but also increases the memory
            requirements. Defaults to `True`.
        mask_column: Name of a point cloud column to be used as a mask for selecting the model input points. If
            specified, the column must contain a boolean mask. Defaults to :code:`None`.
        max_points_per_tile: Maximum number of points that should be contained in a tile. If a tile contains more
            points, `max_points_per_tile` points are randomly sampled from it. Defaults to `None`, which means that all
            points are kept.
        num_workers: Number of worker processes to be used for data loading. Defaults to 1.
        overwrite_cache: Whether cached files should be ignored and overwritten. Defaults to :code:`False`.
        seed: Random seed to be used for seeding random processes, such as data augmentation and shuffling. Defaults to
            :code:`None`, which means that random processes are not seeded.
        semantic_segmentation_target_column: Name of the point cloud column containing the ground truth class IDs for
            semantic segmentation. Defaults to `"classification"`.
        dataset_kwargs: Additional keyword arguments to be passed to the :code:`PanopticSegmentationDataset`.

    Attributes:
        seed: Random seed to be used for seeding random processes.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        batch_size: int,
        file_paths: Sequence[Union[str, Path]],
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        tile_width: float,
        buffer_width: float,
        train: bool,
        *,
        cache_dir: Optional[Union[str, Path]] = None,
        columns: Optional[List[str]] = None,
        extra_columns: Optional[List[str]] = None,
        id_to_class: Optional[Dict[int, str]] = None,
        instance_segmentation_target_column: str = "instance_id",
        load_files_async: bool = True,
        mask_column: Optional[str] = None,
        max_points_per_tile: Optional[int] = None,
        num_workers: int = 1,
        overwrite_cache: bool = False,
        seed: Optional[int] = None,
        semantic_segmentation_target_column: str = "classification",
        **dataset_kwargs: Dict[str, Any],
    ):

        self._batch_size = batch_size
        self._file_paths = file_paths
        self._task = task
        self._tile_width = tile_width
        self._buffer_width = buffer_width
        self._train = train

        self._cache_dir = cache_dir
        self._columns = columns
        self._extra_columns = extra_columns
        self._instance_segmentation_target_column = instance_segmentation_target_column
        self._load_files_async = load_files_async
        self._mask_column = mask_column
        self._max_points_per_tile = max_points_per_tile
        self._num_workers = num_workers
        self._overwrite_cache = overwrite_cache
        self.seed = seed
        self._semantic_segmentation_target_column = semantic_segmentation_target_column
        self._dataset_kwargs = dataset_kwargs

        self._dataset_sizes = {}
        self._class_distribution: Optional[numpy.ndarray] = None
        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            if id_to_class is None:
                raise ValueError(f"id_to_class must not be None for task {task}.")
            num_classes = len(id_to_class)
            self._class_distribution = numpy.zeros(num_classes, dtype=numpy.int64)

        for file_path in self._file_paths:
            columns_to_read = ["x", "y", "z"]
            if task in ["semantic_segmentation", "panoptic_segmentation"]:
                columns_to_read.append(semantic_segmentation_target_column)
            point_cloud = read(file_path, columns=columns_to_read)
            self._dataset_sizes[point_cloud.identifier] = len(point_cloud)

            if task in ["semantic_segmentation", "panoptic_segmentation"]:
                class_indices, counts = numpy.unique(
                    point_cloud[semantic_segmentation_target_column], return_counts=True
                )
                self._class_distribution[class_indices] += counts  # type: ignore[index]

        self._thread_pool = futures.ThreadPoolExecutor()
        self._next_dataset: Optional[futures.Future[PanopticSegmentationDataset]] = None
        self._loader: Optional[Iterable[VariablePointCloudLoader]] = None

        self._shuffling_random_generator = numpy.random.default_rng(seed)
        self._shuffled_file_indices = self._shuffling_random_generator.permutation(len(self._file_paths))
        self._shuffled_file_idx = 0
        self._file_idx = 0

    def __iter__(self) -> "PanopticSegmentationLoader":
        """
        Returns:
            Iterator over the datalaoder.
        """

        self._shuffling_random_generator = numpy.random.default_rng(self.seed)
        self._shuffled_file_indices = self._shuffling_random_generator.permutation(len(self._file_paths))
        self._shuffled_file_idx = 0
        self._file_idx = self._shuffled_file_indices[self._shuffled_file_idx]
        self._next_dataset = None
        self._load_next_file()

        return self

    def _create_random_generators(self) -> Tuple[numpy.random.Generator, Optional[torch.Generator]]:
        """
        Creates new random generators seeded with :code:`self.seed`.

        Returns: Random generators for numpy and PyTorch.
        """

        numpy_random_generator = numpy.random.default_rng(self.seed)
        if self.seed is not None:
            torch_random_generator = torch.Generator()
            torch_random_generator.manual_seed(self.seed)
        else:
            torch_random_generator = None

        return numpy_random_generator, torch_random_generator

    def _create_dataset(self, generator: Optional[numpy.random.Generator] = None) -> PanopticSegmentationDataset:
        """
        Creates a dataset for the next point cloud file to be loaded.

        Args:
            generator: Numpy random generator to be used for data shuffling. Defaults to :code:`None`, which means that
                the default numpy random generator is used.

        Returns:
            Dataset representing the next point cloud file.
        """

        columns_to_load = ["x", "y", "z"]
        if self._task in ["semantic_segmentation", "panoptic_segmentation"]:
            columns_to_load.append(self._semantic_segmentation_target_column)
        if self._task in ["instance_segmentation", "panoptic_segmentation"]:
            columns_to_load.append(self._instance_segmentation_target_column)
        if self._columns is not None:
            columns_to_load.extend([column for column in self._columns if column not in columns_to_load])
        if self._extra_columns is not None:
            columns_to_load.extend([column for column in self._extra_columns if column not in columns_to_load])
        if self._mask_column is not None:
            columns_to_load.append(self._mask_column)

        point_cloud = read(self._file_paths[self._file_idx], columns=columns_to_load)

        transforms: List[Callable[[PointCloud], PointCloud]] = [TranslateToOrigin()]

        if self._train:
            transforms.extend(
                [
                    RandomRotate(generator=generator, inplace=True),
                    RandomShift(generator=generator, inplace=True),
                    RandomJitter(generator=generator, inplace=True),
                    RandomScale(generator=generator, inplace=True),
                ]
            )

        dataset = PanopticSegmentationDataset(
            point_cloud,
            self._task,
            self._tile_width,
            self._buffer_width,
            self._train,
            cache_dir=self._cache_dir,
            columns=self._columns,
            extra_columns=self._extra_columns,
            generator=generator,
            mask_column=self._mask_column,
            max_points_per_tile=self._max_points_per_tile,
            instance_segmentation_target_column=self._instance_segmentation_target_column,
            overwrite_cache=self._overwrite_cache,
            return_not_selected_points=not self._train,
            semantic_segmentation_target_column=self._semantic_segmentation_target_column,
            transforms=transforms,
            **self._dataset_kwargs,  # type: ignore[arg-type]
        )

        return dataset

    def dataset_size(self, dataset_id: str) -> Optional[int]:
        """
        Returns the size of a given dataset.

        Args:
            dataset_id: ID of the dataset whose size should be returned.

        Returns:
            Number of points in the dataset.
        """

        return self._dataset_sizes.get(dataset_id)

    def class_distribution(self) -> Optional[numpy.ndarray]:
        r"""
        Returns:
            Array containing the number of points for each class if task is :code:`"semantic_segmentation"` or
            :code:`panoptic_segmentation`. Otherwise, :code:`None` is returned.

        Shape:
            - Output: :math:`(C)`

              | where
              |
              | :math:`C = \text{ number of classes}`
        """
        return self._class_distribution

    def _create_dataloader(
        self,
        dataset: PanopticSegmentationDataset,
        numpy_generator: Optional[numpy.random.Generator] = None,
        torch_generator: Optional[torch.Generator] = None,
    ) -> VariablePointCloudLoader:
        """
        Creates a data loader for a given dataset.

        Args:
            dataset: Dataset for which to create the dataloader.
            numpy_generator: Numpy random generator to be used for data sampling. Defaults to :code:`None`.
            torch_generator: Pytorch random generator to be used for data shuffling. Defaults to :code:`None`.

        Returns:
            Data loader for the dataset.
        """

        sampler = TileSampler(
            dataset.point_cloud.xyz(),
            self._tile_width,
            dim=2,
            generator=numpy_generator,
            shuffle=self._train,
            random_shift=self._train,
        )

        if self._max_points_per_tile is not None:
            batch_size = None
            max_points_per_batch = self._max_points_per_tile * self._batch_size
        else:
            batch_size = self._batch_size
            max_points_per_batch = None

        loader = VariablePointCloudLoader(
            dataset,
            batch_size=batch_size,
            max_points_per_batch=max_points_per_batch,
            overwrite_cache=self._overwrite_cache,
            num_workers=self._num_workers,
            pin_memory=True,
            generator=torch_generator,
            sampler=sampler,
        )

        return loader

    def _load_next_file(self) -> None:
        """
        Loads a new point cloud file and creates a :code:`PanopticSegmentationDataset` and a
        :code:`VariablePointCloudLoader` from it.
        """

        if self._shuffled_file_idx == len(self._file_paths):
            raise StopIteration()
        del self._loader  # Reset loader before loading new files

        numpy_generator, torch_generator = self._create_random_generators()

        if self._next_dataset is None:
            self._next_dataset = self._thread_pool.submit(self._create_dataset, generator=numpy_generator)

        dataset = self._next_dataset.result()
        dataloader = self._create_dataloader(dataset, numpy_generator=numpy_generator, torch_generator=torch_generator)
        self._loader = iter(dataloader)

        self._shuffled_file_idx += 1
        if self._shuffled_file_idx < len(self._file_paths):
            self._file_idx = self._shuffled_file_indices[self._shuffled_file_idx]

        if self._load_files_async and self._shuffled_file_idx != len(self._file_paths):
            # load the next point cloud file in a background process while iteration over the currently loaded dataset
            self._next_dataset = self._thread_pool.submit(self._create_dataset)
        else:
            self._next_dataset = None

    def __next__(self):
        try:
            next_sample = next(self._loader)
        except StopIteration:
            self._load_next_file()
            next_sample = self.__next__()

        return next_sample
