"""Data loader that wraps multiple point clouds and yields model input tiles centered at precomputed query points."""

__all__ = ["PanopticSegmentationLoader"]

from dataclasses import asdict
from functools import partial
import multiprocessing
from pathlib import Path
from typing import Any, cast, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset, Sampler, SequentialSampler, WeightedRandomSampler

from pointtorch import PointCloud, read
from pointtorch_dev.config.transforms import (
    DataTransformConfig,
    RandomJitterConfig,
    RandomRotateConfig,
    RandomScaleConfig,
    RandomShiftConfig,
    TranslateToOriginConfig,
    TreeMixingConfig,
)
from pointtorch_dev.operations.numpy import tile_point_cloud
from pointtorch_dev.transforms import (
    MultiViewGenerator,
    RandomJitter,
    RandomMirror,
    RandomRotate,
    RandomScale,
    RandomShift,
    TranslateToOrigin,
    TreeMixer,
)
from ._panoptic_segmentation_dataset import PanopticSegmentationDataset
from ._unsupervised_pretraining_dataset import UnsupervisedPretrainingDataset
from ._sample_weighting import sampling_class_weights
from ._regular_sampler import RegularSampler
from ._variable_point_cloud_loader import VariablePointCloudLoader


class PanopticSegmentationLoader(Dataset):  # pylint: disable=too-many-instance-attributes
    r"""
    A data loader that wraps multiple point clouds, each one represented by a :code:`PanopticSegmentationDataset`
    object. The loader is responsible for first determining potential query points of the tiles that afterwards serve
    as model input. For training, these query points are sampled either randomly or regularly across all point clouds,
    where the global class frequencies optionally are also taken into account. For other stages such as validation,
    testing or prediction, sequential sampling over each individual point cloud is used.

    While iterating, the loader delegates requests with a query point to the corresponding dataset object in order to
    compute and return the input tile. The actual number of drawn samples in one iteration is based on the point cloud
    dimensions and given input tile width, and as such is the same in training as well as any other stages.

    Furthermore, this class acts a PyTorch dataset and can be directly accessed via valid query point indices to get the
    corresponding model input tiles.

    Args:
        input_paths: Paths of the point cloud files to be wrapped and used in the loader.
        task: Task for which the loader is to be used: :code:`"panoptic_segmentation"` | :code:`"semantic_segmentation"`
            | :code:`"instance_segmentation"`.
        input_tile_width: Width of the tiles that serve as model input. If :code:`stage` != :code:`"train"`, also used
            as the width of the grid from which to determine query points, which are located at the computed grid cells'
            center positions.
        input_buffer_width: Width of the buffer region to add to each model input tile.
        batch_size: How many input tiles should be sampled for one batch. If :code:`max_points_per_tile` is not
            :code:`None`, the actual batch size may differ from this value, as, in this case, tiles are added to a batch
            as long as the batch contains less than :code:`max_points_per_tile` * :code:`batch_size` points.
        stage: Which stage of the model pipeline this data loader is to be used for: :code:`"train"` | :code:`"val"` |
            :code:`"test"` | :code:`"predict"`. For all stages other than :code:`"predict"`, every point cloud must
            contain ground truth labels depending on :code:`task`. Data shuffling and data augmentation is applied if
            :code:`stage` == :code:`"train"`.
        cache_dir: Path of a directory to be used for caching internal files.
        apply_random_shift: Whether each query point should be randomly and individually shifted from its original
            location before delegating to the corresponding dataset object. This can increase the model input variety.
            Only relevant, if :code:`stage` == :code:`"train"`. Defaults to :code:`True`.
        columns: Names of the point cloud columns to be provided in the model input tiles. Defaults to :code:`None`,
            which means that only the xyz-coordinates are provided.
        extra_columns: Names of point cloud columns to be provided as separate entries in the tiles. This should be used
            for features that are not used as model input. Defaults to :code:`None`.
        id_to_class: Mapping from numeric semantic class IDs to class names. Defaults to :code:`None`. Must not be
            :code:`None` if :code:`task` is set to :code:`semantic_segmentation` or :code:`panoptic_segmentation`.
        in_memory: Whether the individual datasets should all be kept in memory. If :code:`True` and :code:`stage` !=
            :code:`"train"`, the datasets are not loaded into memory immediately, but one after another during
            sequential sampling in order to limit resource usage. Defaults to :code:`False`.
        input_tile_stride: Stride of the tiles that serve as model input. The stride is only applied when
            :code:`stage != "train"`. The stride must be a positive number that is <= :code:`tile_width`. If not
            specified, the stride is set to :code:`tile_width`.
        instance_segmentation_target_column: Name of the point cloud column containing the ground truth instance IDs for
            instance segmentation. Defaults to `"instance_id"`.
        mask_column: Name of a point cloud column to be used as a mask for selecting the model input points. If
            specified, the column must contain a boolean mask. Defaults to :code:`None`, which means that no point
            masking is applied.
        max_points_per_tile: Maximum number of points that should be contained in a model input tile. If a tile contains
            more points, :code:`max_points_per_tile` points are randomly sampled from it. Defaults to :code:`None`,
            which means that all points are kept.
        max_shift: Maximum absolute shift applied per coordinate dimension of each query point before delegating to the
            corresponding dataset object. Only relevant, if :code:`apply_random_shift` is set to :code:`True`. Defaults
            to :code:`None`, which means that :code:`input_tile_width`/2 is used and that the original query point
            location will still be part of the resulting model input tile.
        num_workers: Number of worker processes to be used for data loading. Defaults to `1`. If set to a negative
            number, the number of worker processes is set to the number of CPU cores. If set to `0`, one worker is used.
        overwrite_cache: Whether cached files should be ignored and overwritten. Defaults to :code:`False`.
        sampling_class_weight: If :code:`stage` == :code:`"train"` and :code:`sampling_mode` is
            :code:`"random_class_weighted"` or :code:`"regular_class_weighted"`, weighting scheme used for sampling
            query points: :code:`"unweighted"` | :code:`"linear"` | :code:`"square_root"`. Determines the importance of
            each query point as model input tile center by considering the highest class weight of all points in its
            local query tile, where those weights depend on the global class frequencies. Defaults to
            :code:`"square_root"`.
        sampling_mode: If :code:`stage` == :code:`"train"`, the method of sampling query points as model input tile
            centers: :code:`"random_class_weighted"` | :code:`"regular"` | :code:`"regular_class_weighted"`. In case of
            :code:`"random_class_weighted"` uses weighted random sampling, otherwise a regular sampling approach. If
            `"class_weighted"` is part of the name, the sampling is influenced by the global class frequencies. The
            specific weighting of classes is specified through :code:`sampling_class_weight`. Defaults to
            :code:`"regular"`.
        sampling_radius: If :code:`stage` == :code:`"train"` and :code:`sampling_mode` is :code:`"regular"` or
            :code:`"regular_class_weighted"`, radius to use for computing the neighboring query points of a newly
            sampled query point. Subsequently, the probability of later selecting these neighbors in the regular
            sampling is reduced. Defaults to :code:`None`, which means that :code:`input_tile_width` * 2 / 3 is used as
            radius.
        sampling_tile_width: If :code:`stage` == :code:`"train"`, width of the grid from which to select query points
            during the input sampling. Unless further shifted through :code:`apply_random_shift` being :code:`True`, the
            query points are located at the computed grid cells' center positions. Defaults to :code:`None`, which means
            that :code:`input_tile_width` / 10 is used as query tile width.
        seed: Integer seed to be used for seeding random processes, such as data augmentation and query point shifting.
            Defaults to :code:`None`, which means that random processes are not seeded.
        semantic_segmentation_target_column: Name of the point cloud column containing the ground truth class IDs for
            semantic segmentation. Defaults to `"classification"`.
        transforms: List of transform configs or callabale transforms to apply to each model-input tile. If set to
            :code:`None`, the following transforms are used with their default parameters: :code:`TranslateToOrigin`,
            and during training, :code:`RandomRotate`, :code:`RandomShift`, :code:`RandomJitter`,
            and :code:`RandomScale`.
        tree_mixing_config: Configuration of a :code:`TreeMixer` object that is passed to each point cloud's
            :code:`PanopticSegmentationDataset`. It is used for data augmentation by probabilistically switching tree
            instances from across the instances of all point clouds. Only relevant, if :code:`train` is :code:`True` and
            :code:`task` is :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"`. Defaults to
            :code:`None`, which means that this data augmentation is not applied.
        use_variable_batching: Whether batches with a variable number of tiles (and a fixed maximum number of points)
            should be used. If set to :code:`False`, each batch will include exactly :code:`batch_size` tiles.
        dataset_kwargs: Additional keyword arguments to be passed to the :code:`PanopticSegmentationDataset` of each
            point cloud.

    Raises:
        ValueError:
              | If :code:`input_paths` is empty.
              | If :code:`batch_size` is not a positive integer.
              | If :code:`input_tile_width` is not a positive number.
              | If :code:`input_buffer_width` is a negative number.
              | If the given point cloud does not contain all required ground truth labels
                (:code:`instance_segmentation_target_column`, :code:`semantic_segmentation_target_column`) depending
                on :code:`task`.
              | If :code:`mask_column` is specified, but not present in the given point cloud's columns.
              | If :code:`id_to_class` is not specified in the :code:`semantic_segmentation` or
                :code:`panoptic_segmentation` task.
              | If any of :code:`max_points_per_tile`, :code:`max_shift`, :code:`sampling_radius` or
                :code:`sampling_tile_width` is specified, but not a positive number.
              | If :code:`task` is :code:`instance_segmentation` and :code:`sampling_mode` is
                :code:`random_class_weighted` or :code:`regular_class_weighted`.
              | If :code:`task` is :code:`unsupervised_pretraining` and :code:`view_generator` is :code:`None`.

    Attributes:
        seed: If specified, integer seed used for seeding random processes.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, too-many-branches, too-many-statements
        self,
        input_paths: Union[List[str], List[Path]],
        task: Literal[
            "panoptic_segmentation", "semantic_segmentation", "instance_segmentation", "unsupervised_pretraining"
        ],
        input_tile_width: float,
        input_buffer_width: float,
        batch_size: int,
        stage: Literal["train", "val", "test", "predict"],
        cache_dir: Union[str, Path],
        *,
        apply_random_shift: bool = True,
        columns: Optional[List[str]] = None,
        extra_columns: Optional[List[str]] = None,
        id_to_class: Optional[Dict[int, str]] = None,
        in_memory: bool = False,
        input_tile_stride: Optional[float] = None,
        instance_segmentation_target_column: str = "instance_id",
        invalid_instance_id: int = -1,
        mask_column: Optional[str] = None,
        max_points_per_tile: Optional[int] = None,
        max_shift: Optional[float] = None,
        num_workers: int = 1,
        overwrite_cache: bool = False,
        sampling_class_weight: Literal["unweighted", "linear", "square_root"] = "square_root",
        sampling_mode: Literal["random_class_weighted", "regular", "regular_class_weighted"] = "regular",
        sampling_radius: Optional[float] = None,
        sampling_tile_width: Optional[float] = None,
        seed: Optional[int] = None,
        semantic_segmentation_target_column: str = "classification",
        transforms: Optional[Sequence[Union[DataTransformConfig, Callable[[PointCloud], PointCloud]]]] = None,
        tree_mixing_config: Optional[TreeMixingConfig] = None,
        use_variable_batching: bool = True,
        **dataset_kwargs,
    ):
        if len(input_paths) == 0:
            raise ValueError("Input paths are empty.")

        if batch_size <= 0:
            raise ValueError(f"Batch size must be positive: {batch_size}.")

        if input_tile_width <= 0:
            raise ValueError(f"Input tile width must be positive: {input_tile_width}.")

        if input_buffer_width < 0:
            raise ValueError(f"Input buffer width must be non-negative: {input_buffer_width}.")

        if id_to_class is None and task in ["semantic_segmentation", "panoptic_segmentation"]:
            raise ValueError(f"id_to_class must be specified for task '{task}'.")

        if max_points_per_tile is not None and max_points_per_tile <= 0:
            raise ValueError(f"If specified, maximum points per tile must be positive: {max_points_per_tile}.")

        if max_shift is not None and max_shift < 0:
            raise ValueError(f"If specified, maximum shift must be non-negative: {max_shift}.")

        if task == "instance_segmentation" and sampling_mode in ["random_class_weighted", "regular_class_weighted"]:
            raise ValueError(f"Sampling mode {sampling_mode} is not applicable for instance segmentation.")

        if sampling_tile_width is not None and sampling_tile_width <= 0:
            raise ValueError(f"If specified, sampling tile width must be positive: {sampling_tile_width}.")

        self._task = task
        self._batch_size = batch_size
        self._stage = stage
        self._in_memory = in_memory
        self._max_points_per_tile = max_points_per_tile
        self._use_variable_batching = use_variable_batching
        if num_workers > 0:
            self._num_workers = num_workers
        elif num_workers == 0:
            self._num_workers = 1
        else:
            self._num_workers = multiprocessing.cpu_count()
        self._seed = seed

        self._apply_random_shift = stage == "train" and apply_random_shift
        self._max_shift = max_shift if max_shift is not None else input_tile_width / 2
        self._sampling_class_weight = sampling_class_weight
        self._sampling_mode = sampling_mode
        self._sampling_radius = sampling_radius if sampling_radius is not None else input_tile_width * 2 / 3
        self._sampling_tile_width = sampling_tile_width if sampling_tile_width is not None else input_tile_width / 10
        self._num_classes = len(id_to_class) if id_to_class is not None else -1
        self._dataset_sizes: Dict[str, int] = {}
        self._global_class_counts: Optional[npt.NDArray] = None

        self._generator = np.random.default_rng(self._seed)

        if (
            tree_mixing_config is not None
            and self._stage == "train"
            and task in ["instance_segmentation", "panoptic_segmentation"]
        ):
            tree_mixer = TreeMixer(
                instance_id_column=instance_segmentation_target_column,
                invalid_instance_id=invalid_instance_id,
                inplace=True,
                generator=self._generator,
                **asdict(tree_mixing_config),
            )
        else:
            tree_mixer = None

        self._view_generator = None
        if task == "unsupervised_pretraining":
            if "view_generator" in dataset_kwargs and dataset_kwargs["view_generator"] is not None:
                self._view_generator = dataset_kwargs["view_generator"]
            else:
                raise ValueError("View generator must be specified for unsupervised pretraining task.")

        with multiprocessing.Pool(processes=self._num_workers) as mp_pool:
            results = mp_pool.map(
                partial(
                    self._create_dataset,
                    numpy_generator=self._generator,
                    input_tile_width=input_tile_width,
                    input_buffer_width=input_buffer_width,
                    cache_dir=cache_dir,
                    columns=columns,
                    extra_columns=extra_columns,
                    id_to_class=id_to_class,
                    input_tile_stride=input_tile_stride,
                    instance_segmentation_target_column=instance_segmentation_target_column,
                    mask_column=mask_column,
                    overwrite_cache=overwrite_cache,
                    semantic_segmentation_target_column=semantic_segmentation_target_column,
                    transforms=transforms,
                    dataset_kwargs=dataset_kwargs,
                ),
                input_paths,
            )

        (
            datasets,
            num_samples_per_dataset,
            query_points_per_dataset,
            sampling_tile_class_counts_per_dataset,
        ) = zip(*results)

        self._datasets: List[PanopticSegmentationDataset] = datasets
        self._dataset_end_indices = np.cumsum([len(x) for x in query_points_per_dataset])
        self._dataset_sizes = {dataset.dataset_id: len(dataset) for dataset in datasets}
        self._num_samples = int(np.sum(num_samples_per_dataset))

        self._query_points: npt.NDArray = np.concatenate(query_points_per_dataset, axis=0)
        self._offset_query_points: Optional[npt.NDArray] = None
        if stage == "train" and sampling_mode in ["regular", "regular_class_weighted"]:
            self._offset_query_points = self._compute_offset_query_points()

        self._sampling_tile_class_counts: Optional[npt.NDArray] = None
        if stage == "train" and task in ["semantic_segmentation", "panoptic_segmentation"]:
            self._sampling_tile_class_counts = np.concatenate(sampling_tile_class_counts_per_dataset, axis=0)

        self._global_class_counts = None
        if stage != "predict" and task in ["semantic_segmentation", "panoptic_segmentation"]:
            semantic_class_counts_per_dataset = [dataset.semantic_class_distribution() for dataset in self._datasets]
            self._global_class_counts = np.sum(semantic_class_counts_per_dataset, axis=0)

        if tree_mixer is not None:
            tree_mixer.set_datasets(self._datasets)
            for dataset in self._datasets:  # set explicitly, since multiprocessing would create copies of the mixer
                dataset.tree_mixer = tree_mixer

    def _create_dataset(  # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
        self,
        file_path: Union[str, Path],
        numpy_generator: np.random.Generator,
        input_tile_width: float,
        input_tile_stride: Optional[float],
        input_buffer_width: float,
        cache_dir: Union[str, Path],
        columns: Optional[List[str]],
        extra_columns: Optional[List[str]],
        id_to_class: Optional[Dict[int, str]],
        instance_segmentation_target_column: str,
        mask_column: Optional[str],
        overwrite_cache: bool,
        semantic_segmentation_target_column: str,
        transforms: Optional[Sequence[Union[DataTransformConfig, Callable[[PointCloud], PointCloud]]]],
        dataset_kwargs: Dict[str, Any],
    ) -> Tuple[PanopticSegmentationDataset, int, npt.NDArray, Optional[npt.NDArray]]:
        r"""
        Creates a :code:`PanopticSegmentationDataset` object wrapping the point cloud that is represented by the given
        file. All arguments not explicitly stated in this description are explained individually in this class'
        constructor description.

        Args:
            file_path: Path to a file representing a point cloud that is to be wrapped in the dataset.
            numpy_generator: Numpy random generator to be used for data shuffling and augmentation.

        Returns: A tuple with the following elements:
            - :code:`dataset`: The dataset object.
            - :code:`num_samples`: The number of samples to be drawn from the dataset.
            - :code:`query_points`: An array of the potential query points for model input tiles.
            - :code:`sampling_tile_class_counts`: An array of the semantic class counts per sampling tile (length then
              equal to the number of query points) if :code:`stage` == :code:`"train"`, else :code:`None`.

            Note that the number of query points depends on whether the training stage is activated or any other stage.

        Raises:
            ValueError:
                  | If the given point cloud does not contain all required ground truth labels
                    (:code:`instance_segmentation_target_column`, :code:`semantic_segmentation_target_column`) depending
                    on :code:`task`.
                  | If :code:`mask_column` is specified, but not present in the given point cloud's columns.

        Shape:
            - Output:
                - :code:`query_points`: :math:`(Q, D)`
                - :code:`sampling_tile_class_counts`: :math:`(Q, C)`

              | where
              |
              | :math:`Q` = total number of query points
              | :math:`D` = number of coordinate dimensions
              | :math:`C` = number of classes
        """

        columns_to_load = ["x", "y", "z"]
        if self._stage != "predict" and self._task in ["semantic_segmentation", "panoptic_segmentation"]:
            columns_to_load.append(semantic_segmentation_target_column)
        if self._stage != "predict" and self._task in ["instance_segmentation", "panoptic_segmentation"]:
            columns_to_load.append(instance_segmentation_target_column)
        if columns is not None:
            columns_to_load.extend([column for column in columns if column not in columns_to_load])
        if extra_columns is not None:
            columns_to_load.extend([column for column in extra_columns if column not in columns_to_load])
        if mask_column is not None:
            columns_to_load.append(mask_column)

        # depending on the point cloud's file format and according internal reader, this operation could already fail
        # because of missing columns from columns_to_load
        point_cloud = read(file_path, columns=columns_to_load)

        transform_objects = self._create_transforms(transforms, numpy_generator)

        if self._task == "unsupervised_pretraining":
            dataset = UnsupervisedPretrainingDataset(
                point_cloud,
                input_tile_width,
                input_buffer_width,
                cache_dir,
                columns=columns,
                extra_columns=extra_columns,
                generator=numpy_generator,
                id_to_class=id_to_class,
                in_memory=self._stage == "train" and self._in_memory,
                mask_column=mask_column,
                max_points_per_view=self._max_points_per_tile,
                overwrite_cache=overwrite_cache,
                return_not_selected_points=self._stage != "train",
                transforms=transform_objects,
                **dataset_kwargs,
            )
        else:
            dataset = PanopticSegmentationDataset(  # type: ignore[assignment]
                point_cloud,
                self._task,
                input_tile_width,
                input_buffer_width,
                self._stage,
                cache_dir,
                center_width=input_tile_stride,
                columns=columns,
                extra_columns=extra_columns,
                generator=numpy_generator,
                id_to_class=id_to_class,
                in_memory=self._stage == "train" and self._in_memory,
                instance_segmentation_target_column=instance_segmentation_target_column,
                mask_column=mask_column,
                max_points_per_tile=self._max_points_per_tile,
                overwrite_cache=overwrite_cache,
                return_not_selected_points=self._stage != "train",
                semantic_segmentation_target_column=semantic_segmentation_target_column,
                transforms=transform_objects,
                **dataset_kwargs,
            )

        tile_indices, query_points, _ = tile_point_cloud(
            point_cloud.xyz(),
            input_tile_width,
            dim=2,
            point_origin=dataset.tile_origin,
            stride=input_tile_stride if self._stage != "train" else None,
            return_points_per_tile=False,
        )

        num_samples = len(tile_indices)  # in all stages make number of samples based on input tile width

        sampling_tile_class_counts: Optional[npt.NDArray] = None
        if self._stage == "train":
            tile_indices, query_points, point_indices_per_tile = tile_point_cloud(
                point_cloud.xyz(),
                self._sampling_tile_width,
                dim=2,
                point_origin=dataset.tile_origin,
                return_points_per_tile=True,
            )

            if self._task in ["semantic_segmentation", "panoptic_segmentation"]:
                sampling_tile_class_counts = np.array(
                    [
                        np.bincount(
                            point_cloud[semantic_segmentation_target_column].iloc[idx],
                            minlength=self._num_classes,
                        )
                        for idx in cast(List[npt.NDArray], point_indices_per_tile)
                    ]
                )

        return dataset, num_samples, query_points, sampling_tile_class_counts

    def _create_transforms(
        self,
        transforms: Optional[Sequence[Union[DataTransformConfig, Callable[[PointCloud], PointCloud]]]],
        numpy_generator: np.random.Generator,
    ) -> List[Callable[[PointCloud], PointCloud]]:
        """
        Creates the point cloud transforms to be applied by the wrapped datasets.

        Args:
            transforms: User-configured transforms. If :code:`None`, the historical default transforms are used.
            numpy_generator: Random generator shared with the dataloader.

        Returns:
            Instantiated transforms.

        Raises:
            ValueError: If invalid transform types are used in :code:`transforms`.
        """

        if transforms is None:
            transform_configs: List[Union[Callable[[PointCloud], PointCloud], DataTransformConfig]] = [
                TranslateToOriginConfig()
            ]
            if self._stage == "train":
                transform_configs.extend(
                    [RandomRotateConfig(), RandomShiftConfig(), RandomJitterConfig(), RandomScaleConfig()]
                )
        else:
            transform_configs = list(transforms)

        transform_classes = {
            "random_jitter": RandomJitter,
            "random_mirror": RandomMirror,
            "random_rotate": RandomRotate,
            "random_scale": RandomScale,
            "random_shift": RandomShift,
            "translate_to_origin": TranslateToOrigin,
        }
        transform_objects: List[Callable[[PointCloud], PointCloud]] = []

        for transform_config in transform_configs:
            if not isinstance(transform_config, DataTransformConfig):
                transform_objects.append(transform_config)
                continue

            transform_kwargs = asdict(transform_config)
            transform_type = transform_kwargs.pop("type")

            if transform_type not in transform_classes:
                raise ValueError(f"Invalid data transform type: {transform_type}.")

            transform_kwargs["inplace"] = True
            if transform_type != "translate_to_origin":
                transform_kwargs["generator"] = numpy_generator

            transform_objects.append(transform_classes[transform_type](**transform_kwargs))

        return transform_objects

    def _compute_offset_query_points(self) -> npt.NDArray:
        r"""
        Applies an offset to the x-coordinate of the precomputed query points, where this offset is identical for all
        query points belonging to the same point cloud. The offsetting guarantees that query points of different point
        clouds do not overlap in a range of :code:`self._sampling_radius`, which is assumed by the regular sampling
        approach.

        Returns: The offset query points.

        Shape:
            - Output: :math:`(N, D)`

              | where
              |
              | :math:`N` = total number of query points
              | :math:`D` = number of coordinate dimensions
        """

        all_offset_query_points: List[npt.NDArray] = []
        global_x_offset = 0.0
        start_idx = 0

        for i, end_idx in enumerate(self._dataset_end_indices):
            query_points = self._query_points[start_idx:end_idx]
            offset_query_points = query_points - query_points.min(axis=0)
            if i > 0:
                offset_query_points[:, 0] += global_x_offset + 2 * self._sampling_radius
            all_offset_query_points.append(offset_query_points)
            global_x_offset = float(offset_query_points[:, 0].max())
            start_idx = end_idx

        return np.concatenate(all_offset_query_points, axis=0)

    def _create_data_loader(  # pylint: disable=too-many-branches
        self,
        numpy_generator: Optional[np.random.Generator] = None,
        torch_generator: Optional[torch.Generator] = None,
    ) -> VariablePointCloudLoader:
        """
        Creates a data loader for the dataset that this class represents.

        Args:
            numpy_generator: Numpy random generator to be used for data sampling. Defaults to :code:`None`.
            torch_generator: PyTorch random generator to be used for data sampling. Defaults to :code:`None`.

        Returns:
            Data loader for the dataset.
        """

        if self._max_points_per_tile is not None and self._use_variable_batching:
            max_points_per_batch = self._max_points_per_tile * self._batch_size
            batch_size = None
        else:
            max_points_per_batch = None
            batch_size = self._batch_size

        sampler: Sampler
        if self._stage == "train":
            class_labels: Optional[npt.NDArray] = None
            class_weights: Optional[npt.NDArray] = None

            if self._task in ["semantic_segmentation", "panoptic_segmentation"] and (
                self._sampling_mode in ["random_class_weighted", "regular_class_weighted"]
            ):
                assert self._global_class_counts is not None and self._sampling_tile_class_counts is not None

                class_weights = sampling_class_weights(self._sampling_class_weight, self._global_class_counts)

                per_point_class_weights = np.expand_dims(class_weights, axis=0).repeat(len(self._query_points), axis=0)
                class_labels = ((self._sampling_tile_class_counts > 0) * per_point_class_weights).argmax(axis=-1)

            if self._sampling_mode == "random_class_weighted":
                point_weights = class_weights[class_labels].tolist()  # type: ignore[index]
                sampler = WeightedRandomSampler(
                    weights=point_weights,
                    # add some additional samples since some samples may be empty (those are skipped) and the
                    # final control over the number of samples lies in the VariablePointCloudLoader
                    num_samples=self._num_samples + int(np.ceil(self._num_samples / 3)),
                    replacement=True,
                    generator=torch_generator,
                )
            else:  # self._sampling_mode in ["regular", "regular_class_weighted"]
                if self._sampling_mode == "regular_class_weighted":
                    class_weights = class_weights * self._global_class_counts  # type: ignore[operator]
                else:
                    class_labels, class_weights = None, None
                sampler = RegularSampler(
                    points=self._offset_query_points,  # type: ignore[arg-type]
                    # add some additional samples since some samples may be empty (those are skipped) and the
                    # final control over the number of samples lies in the VariablePointCloudLoader
                    num_samples=self._num_samples + int(np.ceil(self._num_samples / 3)),
                    radius=self._sampling_radius,
                    class_labels=class_labels,
                    class_weights=class_weights,
                    dim=2,
                    generator=numpy_generator,
                )
        else:
            sampler = SequentialSampler(self._query_points)

        if self._task == "unsupervised_pretraining":
            point_count_keys = []
            num_global_views = cast(MultiViewGenerator, self._view_generator).num_global_views
            num_local_views = cast(MultiViewGenerator, self._view_generator).num_local_views
            point_count_keys.extend([f"points_global_view_{i}" for i in range(num_global_views)])
            point_count_keys.extend([f"points_local_view_{i}" for i in range(num_local_views)])
        else:
            point_count_keys = ["points"]

        return VariablePointCloudLoader(
            self,  # loader also acts as dataset
            point_count_keys,
            batch_size=batch_size,
            max_points_per_batch=max_points_per_batch,
            num_samples=self._num_samples if self._stage == "train" else None,
            num_workers=self._num_workers,
            pin_memory=True,
            sampler=sampler,
            generator=torch_generator,
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        r"""
        Returns a point cloud tile, which is retrieved from a :code:`PanopticSegmentationDataset` object via a query
        point inferred from the specified global query point index. If :code:`self._apply_random_shift` is :code:`True`,
        a freshly sampled offset is added per original query point coordinate.

        Also, if :code:`self._stage` != :code:`"train"` and :code:`self._in_memory` is :code:`True`, loads all internal
        point cloud tiles of the respective dataset into memory, in case the requested query point is the first
        belonging to the dataset.

        Args:
            index: The global index of the original query point to be used as the model input tile's center, which might
                be shifted first.

        Returns:
            A dictionary containing the tile's point coordinates among other information. For more details, see
            :code:`PanopticSegmentationDataset::__getitem__`.

        Raises:
            KeyError: If :code:`index` is negative or if it is larger than or equal to the number of precomputed query
                points, which is based on :code:`self._sampling_tile_width` in the training stage and
                :code:`input_tile_width` (constructor argument) in any other stage.
        """

        if index < 0 or index >= len(self._query_points):
            raise KeyError(f"Index is out of range [0, number of query points), got {index}.")

        dataset_idx = np.argmax(self._dataset_end_indices > index)
        if self._stage != "train" and self._in_memory:
            if dataset_idx == 0:
                if index == 0:
                    self._datasets[dataset_idx].load_tiles()
            else:
                if index == self._dataset_end_indices[dataset_idx - 1]:
                    self._datasets[dataset_idx - 1].unload_tiles()
                    self._datasets[dataset_idx].load_tiles()

        query_point = self._query_points[index]
        if self._apply_random_shift:
            offset = self._generator.uniform(-self._max_shift, self._max_shift, query_point.shape)
            query_point = query_point + offset

        return self._datasets[dataset_idx][query_point]

    def __iter__(self) -> Iterator[Dict[str, Union[torch.Tensor, List[torch.Tensor]]]]:
        """
        Returns an iterator over the loader. Each call to the iterator yields a batch of model input tiles corresponding
        to the underlying :code:`VariablePointCloudLoader` instance and its collate function.
        """

        # reset seed to create freshly seeded random generator
        self.set_seed(self._seed)

        torch_generator = torch.Generator().manual_seed(self._seed) if self._seed is not None else None

        data_loader = self._create_data_loader(self._generator, torch_generator)

        return iter(data_loader)

    def set_seed(self, seed: Optional[int]) -> None:
        """
        Sets a new seed and updates the random generator of the dataloader and the datasets using the new seed.
        """

        self._seed = seed
        self._generator = np.random.default_rng(self._seed)

        for dataset in self._datasets:
            dataset.set_generator(self._generator)

    def semantic_class_distribution(self) -> Optional[npt.NDArray]:
        r"""
        Returns the frequency distribution of semantic classes across all point clouds that contain classes.
        If no point cloud contains semantic classes, returns :code:`None`.

        Shape:
            - Output: :math:`(C)`

              | where
              |
              | :math:`C` = number of classes
        """

        return self._global_class_counts

    def dataset_size(self, dataset_id: str) -> Optional[int]:
        """
        Returns the size of a given dataset, if it exists.

        Args:
            dataset_id: ID of the dataset whose size should be returned.

        Returns:
            Number of points in the dataset, or :code`None`, if the dataset does not exist.
        """

        return self._dataset_sizes.get(dataset_id)
