"""Data loader that wraps multiple point clouds and yields model input tiles centered at precomputed query points."""  # pylint: disable=too-many-lines

__all__ = ["PanopticSegmentationLoader"]

from dataclasses import asdict
from functools import partial
import multiprocessing
from pathlib import Path
from typing import Any, cast, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset, RandomSampler, Sampler, SequentialSampler, WeightedRandomSampler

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
    RemapClasses,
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
        file_ids: File IDs of the input point cloud files. Must have the same length as :code:`input_file_paths`.
        task: Task for which the loader is to be used: :code:`"panoptic_segmentation"` | :code:`"semantic_segmentation"`
            | :code:`"instance_segmentation"`.
        input_tile_width: Width of the tiles that serve as model input. If :code:`stage` != :code:`"train"`, also used
            as the width of the grid from which to determine query points, which are located at the center positions of
            the grid cells that contain model input points (i.e., points selected by :code:`mask_column`, if
            specified).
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
        class_distribution: Distribution of semantic classes in the input point clouds. Must be provided when
            :code:`stage` is :code:`"train"` and :code:`task` is :code:`"semantic_segmentation"` or
            :code:`panoptic_segmentation`.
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
        invalid_instance_id: ID assigned to points not belonging to any instance. Valid instance IDs must be
            consecutive and start at :code:`invalid_instance_id + 1`. Defaults to :code:`-1`.
        unlabeled_instance_id: ID assigned to points without instance labels. These points are ignored for instance
            target preprocessing, instance offset computation, instance size-ratio computation, and tree mixing.
            Defaults to :code:`None`.
        mask_column: Name of a point cloud column to be used as a mask for selecting the model input points. If
            specified, the column must contain a boolean mask. Defaults to :code:`None`, which means that no point
            masking is applied. In the :code:`"predict"` stage, input files with a mask column are expected to be
            full-resolution point clouds with a :code:`"voxel_index"` column, while input files without a mask column
            are expected to be downsampled point clouds with a :code:`"full_resolution_index"` column.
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
        sampling_class_weight: If :code:`stage` == :code:`"train"`, weighting scheme used for sampling query points:
            :code:`"unweighted"` | :code:`"linear"` | :code:`"square_root"`. Determines the importance of
            each query point as model input tile center by considering the highest class weight of all points in its
            local query tile, where those weights depend on the global class frequencies. Defaults to
            :code:`"unweighted"`.
        sampling_mode: If :code:`stage` == :code:`"train"`, the method of sampling query points as model input tile
            centers: :code:`"random"` | :code:`"regular"`. If :code:`sampling_class_weight` != :code:`"unweighted"`,
            sampling is weighted by the global class frequencies. Defaults to :code:`"random"`.
        sampling_radius: If :code:`stage` == :code:`"train"` and :code:`sampling_mode` is :code:`"regular"`, radius to
            use for computing the neighboring query points of a newly sampled query point. Subsequently, the probability
            of later selecting these neighbors in the regular sampling is reduced. Defaults to :code:`None`, which means
            that :code:`input_tile_width` * 2 / 3 is used as radius.
        sampling_tile_width: If :code:`stage` == :code:`"train"`, width of the grid from which to select query points
            during the input sampling. Unless further shifted through :code:`apply_random_shift` being :code:`True`, the
            query points are located at the computed grid cells' center positions. Defaults to :code:`None`, which means
            that :code:`input_tile_width` / 10 is used as query tile width.
        seed: Integer seed to be used for seeding random processes, such as data augmentation and query point shifting.
            Defaults to :code:`None`, which means that random processes are not seeded.
        semantic_segmentation_target_column: Name of the point cloud column containing the ground truth class IDs for
            semantic segmentation. Defaults to `"classification"`.
        train_transforms: List of transform configs or callable transforms to apply to each model-input tile if
            :code:`stage` is :code:`"train"`. Defaults to :code:`None`, which means that :code:`transforms` are also
            used in training. Setting this argument allows to use data augmentation in training without applying it in
            the other stages.
        transforms: List of transform configs or callable transforms to apply to each model-input tile. In training,
            :code:`train_transforms` are applied instead if they are set. If set to :code:`None`, the following
            transforms are used with their default parameters: :code:`TranslateToOrigin`, and during training,
            :code:`RandomRotate`, :code:`RandomShift`, :code:`RandomJitter`, and :code:`RandomScale`.
        tree_mixing_config: Configuration of a :code:`TreeMixer` object that is passed to each point cloud's
            :code:`PanopticSegmentationDataset`. It is used for data augmentation by probabilistically switching tree
            instances from across the instances of all point clouds. Only relevant, if :code:`train` is :code:`True` and
            :code:`task` is :code:`"instance_segmentation"` or :code:`"panoptic_segmentation"`. Defaults to
            :code:`None`, which means that this data augmentation is not applied.
        use_variable_batching: Whether batches with a variable number of tiles (and a fixed maximum number of points)
            should be used. If set to :code:`False`, each batch will include exactly :code:`batch_size` tiles.
        labeling_types: Dictionary mapping point cloud IDs to labeling types in case the point clouds contain
            heterogenous semantic labels. Only relevant if :code:`task` is :code:`"semantic_segmentation"` or
            :code:`"panoptic_segmentation"`. Defaults to :code:`None`, indicating that all point clouds are labeled with
            the same set of semantic classes.
        allow_partial_labels: Whether the label remapping applied to heterogenous datasets should include data with only
            partially compatible labels. If :code:`False`, only fully compatible labeling types are remapped. Defaults
            to :code:`True`.
        class_aggregation_per_labeling_type: Dictionary defining per-labeling-type class aggregations for datasets with
            heterogeneous labels. The keys of the dictionary are the labeling type IDs and the values are dictionaries
            mapping aggregated class names to lists containing the names of the aggregated subclasses. Defaults to
            :code:`None`. Must be specified if :code:`labeling_types` is not :code:`None`.
        class_distribution_per_labeling_type: Dictionary containing the per-labeling-type semantic class distributions
            for datasets with heterogeneous labels. The keys of the dictionary are the labeling type IDs and the values
            numpy arrays defining the class distribution. Defaults to :code:`None`. Must be specified if
            :code:`labeling_types` is not :code:`None`.
        class_to_id_per_labeling_type: Dictionary defining the per-labeling-type class-to-ID mappings for datasets with
            heterogeneous labels. Defaults to :code:`None`. Must be specified if :code:`labeling_types` is not
            :code:`None`.
        sampling_weight_per_labeling_type: Dictionary defining the sampling weight for each labeling type in datasets
            with heterogeneous labels. Defaults to :code:`None`. Must be specified if :code:`labeling_types` is not
            :code:`None` and :code:`sampling_class_weight` != :code:`"unweighted"`. If a dataset contains
            heterogeneous labels, the sampling class weights are computed separately for each labeling type and then
            combined as a weighted sum using the weights defined by :code:`sampling_weight_per_labeling_type`.
        unlabeled_class_id: Semantic class ID that should be assigned to points for which labels cannot be remapped when
            using datasets with heterogenous semantic labels. Defaults to :code:`None`. Must be specified if
            :code:`labeling_types` is not :code:`None`.
        dataset_kwargs: Additional keyword arguments to be passed to the :code:`PanopticSegmentationDataset` of each
            point cloud.

    Raises:
        ValueError:
              | If :code:`input_paths` is empty.
              | If :code:`input_paths` and :code:`file_ids` have different lengths.
              | If :code:`batch_size` is not a positive integer.
              | If :code:`input_tile_width` is not a positive number.
              | If :code:`input_buffer_width` is a negative number.
              | If the given point cloud does not contain all required ground truth labels
                (:code:`instance_segmentation_target_column`, :code:`semantic_segmentation_target_column`) depending
                on :code:`task`.
              | If :code:`mask_column` is specified, but not present in the given point cloud's columns.
              | If :code:`id_to_class` is not specified in the :code:`semantic_segmentation` or
                :code:`panoptic_segmentation` task.
              | If :code:`class_distribution` is not specified when :code:`stage` is :code:`"train" and :code:`task` is
                :code:`"semantic_segmentation"` or :code:`"panoptic_segmentation"` and the datasets include uniform
                semantic segmentation labels.
              | If any of :code:`max_points_per_tile`, :code:`max_shift`, :code:`sampling_radius` or
                :code:`sampling_tile_width` is specified, but not a positive number.
              | If :code:`task` is :code:`instance_segmentation` and :code:`sampling_class_weight` is not
                :code:`"unweighted"`.
              | If :code:`task` is :code:`unsupervised_pretraining` and :code:`view_generator` is :code:`None`.
              | If :code:`labeling_types` is not :code:`None` but :code:`class_aggregation_per_labeling_type,
                :code:`class_to_id_per_labeling_type` or :code:`unlabeled_class_id` are :code:`None`.
              | If :code:`labeling_types` is not :code:`None` and :code:`stage` == :code:`"train"` and
                :code:`class_distribution_per_labeling_type` is :code:`None`.
              | If :code:`labeling_types` is not :code:`None`, :code:`stage` == :code:`"train"`,
                :code:`sampling_class_weight` != :code:`"unweighted"`, and
                :code:`sampling_weight_per_labeling_type` is :code:`None`.

    Attributes:
        seed: If specified, integer seed used for seeding random processes.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, too-many-branches, too-many-statements
        self,
        input_paths: Union[List[str], List[Path]],
        file_ids: List[str],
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
        class_distribution: Optional[npt.NDArray] = None,
        columns: Optional[List[str]] = None,
        extra_columns: Optional[List[str]] = None,
        id_to_class: Optional[Dict[int, str]] = None,
        in_memory: bool = False,
        input_tile_stride: Optional[float] = None,
        instance_segmentation_target_column: str = "instance_id",
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        mask_column: Optional[str] = None,
        max_points_per_tile: Optional[int] = None,
        max_shift: Optional[float] = None,
        num_workers: int = 1,
        overwrite_cache: bool = False,
        sampling_class_weight: Literal["unweighted", "linear", "square_root"] = "unweighted",
        sampling_mode: Literal["random", "regular"] = "random",
        sampling_radius: Optional[float] = None,
        sampling_tile_width: Optional[float] = None,
        seed: Optional[int] = None,
        semantic_segmentation_target_column: str = "classification",
        train_transforms: Optional[Sequence[Union[DataTransformConfig, Callable[[PointCloud], PointCloud]]]] = None,
        transforms: Optional[Sequence[Union[DataTransformConfig, Callable[[PointCloud], PointCloud]]]] = None,
        tree_mixing_config: Optional[TreeMixingConfig] = None,
        labeling_types: Optional[Dict[str, str]] = None,
        allow_partial_labels: bool = True,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_distribution_per_labeling_type: Optional[Dict[str, npt.NDArray]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        sampling_weight_per_labeling_type: Optional[Dict[str, float]] = None,
        unlabeled_class_id: Optional[int] = None,
        use_variable_batching: bool = True,
        **dataset_kwargs,
    ):
        if len(input_paths) != len(file_ids):
            raise ValueError("Input paths and file IDs must have the same length.")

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

        if (
            class_distribution is None
            and stage == "train"
            and task in ["semantic_segmentation", "panoptic_segmentation"]
            and labeling_types is None
        ):
            raise ValueError("Class distribution must be provided for semantic / panoptic segmentation training.")

        if max_points_per_tile is not None and max_points_per_tile <= 0:
            raise ValueError(f"If specified, maximum points per tile must be positive: {max_points_per_tile}.")

        if max_shift is not None and max_shift < 0:
            raise ValueError(f"If specified, maximum shift must be non-negative: {max_shift}.")

        if task == "instance_segmentation" and sampling_class_weight != "unweighted":
            raise ValueError(f"Sampling mode {sampling_mode} is not applicable for instance segmentation.")

        if sampling_tile_width is not None and sampling_tile_width <= 0:
            raise ValueError(f"If specified, sampling tile width must be positive: {sampling_tile_width}.")

        if labeling_types is not None and class_aggregation_per_labeling_type is None:
            raise ValueError(
                "When using heterogenous labels, the class aggregation of each labeling type must be provided."
            )

        if labeling_types is not None and class_to_id_per_labeling_type is None:
            raise ValueError(
                "When using heterogenous labels, the class to ID mapping of each labeling type must be provided."
            )

        if labeling_types is not None and unlabeled_class_id is None:
            raise ValueError("An unlabeled class ID must be provided when using heterogenous labels.")

        if labeling_types is not None and stage == "train" and class_distribution_per_labeling_type is None:
            raise ValueError(
                "When using heterogenous labels, the class distribution of each labeling type must be provided."
            )

        if (
            labeling_types is not None
            and stage == "train"
            and sampling_weight_per_labeling_type is None
            and sampling_class_weight != "unweighted"
        ):
            raise ValueError(
                "When using heterogenous labels together with class-weighted sampling, the sampling weight of each "
                + "labeling type must be provided."
            )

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
        self._class_distribution = class_distribution
        self._unlabeled_class_id = unlabeled_class_id

        self._allow_partial_labels = allow_partial_labels
        self._label_remappers: Optional[Dict[str, RemapClasses]] = None
        self._has_heterogenous_labels = labeling_types is not None
        if self._has_heterogenous_labels:
            self._label_remappers = self._create_label_remappers(
                cast(Dict[int, str], id_to_class),
                cast(Dict[str, Dict[str, List[str]]], class_aggregation_per_labeling_type),
                cast(Dict[str, Dict[str, int]], class_to_id_per_labeling_type),
                cast(int, unlabeled_class_id),
            )

        self._generator = np.random.default_rng(self._seed)

        if (
            tree_mixing_config is not None
            and self._stage == "train"
            and task in ["instance_segmentation", "panoptic_segmentation"]
        ):
            tree_mixer = TreeMixer(
                instance_id_column=instance_segmentation_target_column,
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                inplace=True,
                generator=self._generator,
                allow_partial_labels=allow_partial_labels,
                id_to_class=id_to_class if self._has_heterogenous_labels else None,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=unlabeled_class_id,
                semantic_segmentation_target_column=semantic_segmentation_target_column,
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

        if stage == "train" and train_transforms is not None:
            transforms = train_transforms

        with multiprocessing.Pool(processes=self._num_workers) as mp_pool:
            results = mp_pool.starmap(
                partial(
                    self._create_dataset,
                    numpy_generator=self._generator,
                    input_tile_width=input_tile_width,
                    input_buffer_width=input_buffer_width,
                    cache_dir=cache_dir,
                    columns=columns,
                    extra_columns=extra_columns,
                    generated_extra_columns=["instance_is_swapped"] if tree_mixer is not None else None,
                    input_tile_stride=input_tile_stride,
                    instance_segmentation_target_column=instance_segmentation_target_column,
                    invalid_instance_id=invalid_instance_id,
                    mask_column=mask_column,
                    overwrite_cache=overwrite_cache,
                    semantic_segmentation_target_column=semantic_segmentation_target_column,
                    transforms=transforms,
                    labeling_types=labeling_types,
                    unlabeled_instance_id=unlabeled_instance_id,
                    dataset_kwargs=dataset_kwargs,
                ),
                zip(input_paths, file_ids),
            )

        (
            datasets,
            num_samples_per_dataset,
            query_points_per_dataset,
            sampling_tile_class_counts_per_dataset,
            aggr_sampling_tile_class_counts_per_dataset,
        ) = zip(*results)

        self._datasets: List[PanopticSegmentationDataset] = cast(List[PanopticSegmentationDataset], datasets)
        self._dataset_end_indices = np.cumsum([len(x) for x in query_points_per_dataset])
        self._active_dataset_idx: Optional[int] = None
        self._dataset_sizes = {dataset.dataset_id: len(dataset) for dataset in datasets}
        self._num_samples = int(np.sum(num_samples_per_dataset))

        self._query_points: npt.NDArray = np.concatenate(query_points_per_dataset, axis=0)
        self._offset_query_points: Optional[npt.NDArray] = None
        if stage == "train" and sampling_mode == "regular":
            self._offset_query_points = self._compute_offset_query_points()

        self._sampling_tile_weights: Optional[npt.NDArray] = None
        self._expected_class_distributions: Optional[Dict[str, npt.NDArray]] = None
        if stage == "train" and task in ["semantic_segmentation", "panoptic_segmentation"]:
            sampling_tile_class_counts = {}
            aggr_sampling_tile_class_counts: Optional[Dict[str, npt.NDArray]] = (
                {} if self._sampling_class_weight != "unweighted" else None
            )

            for labeling_type in self._label_remappers or ["full"]:
                sampling_tile_class_counts_list = []
                for sampling_tile_class_counts_i in sampling_tile_class_counts_per_dataset:
                    sampling_tile_class_counts_list.append(sampling_tile_class_counts_i[labeling_type])
                sampling_tile_class_counts[labeling_type] = np.concatenate(sampling_tile_class_counts_list)

                if self._has_heterogenous_labels and aggr_sampling_tile_class_counts is not None:
                    aggr_sampling_tile_class_counts_list = []
                    for aggr_sampling_tile_class_counts_i in aggr_sampling_tile_class_counts_per_dataset:
                        aggr_sampling_tile_class_counts_list.append(aggr_sampling_tile_class_counts_i[labeling_type])
                    aggr_sampling_tile_class_counts[labeling_type] = np.concatenate(
                        aggr_sampling_tile_class_counts_list
                    )

            if self._has_heterogenous_labels:
                sampling_tile_weights, expected_class_distributions = (
                    self._compute_sampling_tile_weights_heterogenous_labels(
                        global_class_distribution_per_labeling_type=cast(
                            Dict[str, npt.NDArray], class_distribution_per_labeling_type
                        ),
                        sampling_tile_class_counts_per_labeling_type=sampling_tile_class_counts,
                        aggr_sampling_tile_class_counts_per_labeling_type=aggr_sampling_tile_class_counts,
                        sampling_weight_per_labeling_type=cast(Dict[str, float], sampling_weight_per_labeling_type),
                    )
                )
            else:
                sampling_tile_weights, expected_class_distributions = (
                    self._compute_sampling_tile_weights_uniform_labels(
                        cast(npt.NDArray, class_distribution),
                        cast(Dict[str, npt.NDArray], sampling_tile_class_counts)["full"],
                    )
                )

            self._sampling_tile_weights = sampling_tile_weights
            self._expected_class_distributions = expected_class_distributions

        if tree_mixer is not None:
            labeling_types_list = None
            if labeling_types is not None:
                labeling_types_list = [labeling_types[file_id] for file_id in file_ids]
            tree_mixer.set_datasets(self._datasets, labeling_types=labeling_types_list)
            for dataset in self._datasets:  # set explicitly, since multiprocessing would create copies of the mixer
                # datasets without instance labels are excluded from tree mixing by the tree mixer, so the tree mixer
                # must not be applied to their tiles
                if dataset.instance_data()[0] is not None:
                    dataset.tree_mixer = tree_mixer

    def _create_label_remappers(
        self,
        full_id_to_class: Dict[int, str],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
        unlabeled_class_id: int,
    ) -> Dict[str, RemapClasses]:
        """
        Creates one :code:`RemapClasses` transform per labeling type for datasets with heterogenous semantic labels.

        The returned transforms remap the class IDs of each labeling type to the respective target labeling type. Labels
        that are not compatible with the target labeling type are set to :code:`unlabeled_class_id`.

        Args:
            full_id_to_class: Mapping from class IDs to class names for the most detailed label space.
            class_aggregation_per_labeling_type: Mapping from labeling type IDs to the corresponding class aggregation.
                Each class aggregation is defined by a dictionary mapping the class names to lists of the
                names of the detailed classes to be aggregated.
            class_to_id_per_labeling_type: Mapping from labeling type IDs to their class-to-ID mappings.
            unlabeled_class_id: Class ID that should be assigned to unlabeled points or points whose semantic labels
                cannot be remapped.

        Returns:
            Dictionary mapping each labeling type ID to a :code:`RemapClasses` transform.
        """

        full_class_to_id = {class_name: class_id for class_id, class_name in full_id_to_class.items()}

        label_remappers = {}
        for labeling_type, classes_to_aggregate in class_aggregation_per_labeling_type.items():
            label_remappers[labeling_type] = RemapClasses(
                full_class_to_id,
                classes_to_aggregate=classes_to_aggregate,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=unlabeled_class_id,
            )

        return label_remappers

    def _create_dataset(  # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, too-many-branches, too-many-statements
        self,
        file_path: Union[str, Path],
        file_id: str,
        numpy_generator: np.random.Generator,
        input_tile_width: float,
        input_tile_stride: Optional[float],
        input_buffer_width: float,
        cache_dir: Union[str, Path],
        columns: Optional[List[str]],
        extra_columns: Optional[List[str]],
        generated_extra_columns: Optional[List[str]],
        instance_segmentation_target_column: str,
        invalid_instance_id: int,
        mask_column: Optional[str],
        overwrite_cache: bool,
        semantic_segmentation_target_column: str,
        transforms: Optional[Sequence[Union[DataTransformConfig, Callable[[PointCloud], PointCloud]]]],
        labeling_types: Optional[Dict[str, str]],
        unlabeled_instance_id: Optional[int],
        dataset_kwargs: Dict[str, Any],
    ) -> Tuple[
        PanopticSegmentationDataset,
        int,
        npt.NDArray,
        Optional[Dict[str, npt.NDArray]],
        Optional[Dict[str, npt.NDArray]],
    ]:
        r"""
        Creates a :code:`PanopticSegmentationDataset` object wrapping the point cloud that is represented by the given
        file. All arguments not explicitly stated in this description are explained individually in this class'
        constructor description.

        Args:
            file_path: Path to a file representing a point cloud that is to be wrapped in the dataset.
            file_id: File ID of the point cloud that should be used as the dataset ID.
            numpy_generator: Numpy random generator to be used for data shuffling and augmentation.
            generated_extra_columns: Names of columns listed in :code:`extra_columns` that are not present in the
                input point clouds but are generated on the fly by data transforms.
        Returns: A tuple with the following elements:
            - :code:`dataset`: The dataset object.
            - :code:`num_samples`: The number of samples to be drawn from the dataset.
            - :code:`query_points`: An array of the potential query points for model input tiles.
            - :code:`class_distributions_per_tile`: A dictionary with the semantic class counts per
              labeling type and sampling tile. The keys of the dictionary are the labeling type IDs (if the dataset has
              uniform labels only a single key :code:`"full"` is present). The values of the dictionary are arrays
              containing the class counts for each sampling tile. The class distributions are not aggregated, i.e., each
              tile contributes its point counts only to the class distribution of its native labeling type. The
              distribution is only provided when :code:`stage` is :code:`"train"` and :code:`task` is
              :code:`"semantic_segmentation"` or :code:`"panoptic_segmentation"`. Otherwise, :code:`None` is returned
              instead.
            - :code:`aggr_class_distributions_per_tile`: A dictionary with the aggregated semantic class counts per
              labeling type and sampling tile. The keys of the dictionary are the labeling type IDs (if the dataset has
              uniform labels only a single key :code:`"full"` is present). The values of the dictionary are arrays
              containing the class counts for each sampling tile. The class distributions are aggregated, i.e., each
              tile contributes its point counts to the class distributions of all compatible labeling types. The
              distribution is only provided if :code:`stage` is :code:`"train"` and :code:`task` is
              :code:`"semantic_segmentation"` or :code:`"panoptic_segmentation"` and :code:`sampling_class_weight` is
              not :code:`"unweighted"`. Otherwise, :code:`None` is returned instead.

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
                - :code:`class_distributions_per_tile[labeling_type]`: :math:`(Q, C_l)`
                - :code:`aggr_class_distributions_per_tile[labeling_type]`: :math:`(Q, C_l)`

              | where
              |
              | :math:`Q` = total number of query points
              | :math:`D` = number of coordinate dimensions
              | :math:`C_l` = number of classes in labeling type l
        """

        columns_to_load = ["x", "y", "z"]
        if self._stage != "predict" and self._task in ["semantic_segmentation", "panoptic_segmentation"]:
            columns_to_load.append(semantic_segmentation_target_column)
        if self._stage != "predict" and self._task in ["instance_segmentation", "panoptic_segmentation"]:
            columns_to_load.append(instance_segmentation_target_column)
        if columns is not None:
            columns_to_load.extend([column for column in columns if column not in columns_to_load])
        if extra_columns is not None:
            columns_to_load.extend(
                [
                    column
                    for column in extra_columns
                    if column not in columns_to_load and column not in (generated_extra_columns or [])
                ]
            )
        if mask_column is not None:
            columns_to_load.append(mask_column)
        # during prediction, the input files are usually the downsampled point clouds, which store the indices of their
        # points in the full-resolution point clouds; if a mask column is used, the input files are the
        # full-resolution point clouds, which store the indices of the points in the downsampled point clouds
        loads_full_resolution_files = self._stage in ["val", "test"] or (
            self._stage == "predict" and mask_column is not None
        )
        if loads_full_resolution_files and "voxel_index" not in columns_to_load:
            columns_to_load.append("voxel_index")
        if self._stage == "predict" and mask_column is None and "full_resolution_index" not in columns_to_load:
            columns_to_load.append("full_resolution_index")

        # depending on the point cloud's file format and according internal reader, this operation could already fail
        # because of missing columns from columns_to_load
        point_cloud = read(file_path, columns=columns_to_load)

        xyz = point_cloud.xyz()
        semantic_labels = None
        if self._stage != "predict" and self._task in ["semantic_segmentation", "panoptic_segmentation"]:
            semantic_labels = point_cloud[semantic_segmentation_target_column].to_numpy(dtype=np.int64)

        transform_objects = self._create_transforms(transforms, numpy_generator)

        if self._task == "unsupervised_pretraining":
            dataset = UnsupervisedPretrainingDataset(
                point_cloud,
                file_id,
                input_tile_width,
                input_buffer_width,
                cache_dir,
                columns=columns,
                extra_columns=extra_columns,
                generator=numpy_generator,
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
                file_id,
                self._task,
                input_tile_width,
                input_buffer_width,
                self._stage,
                cache_dir,
                center_width=input_tile_stride,
                columns=columns,
                extra_columns=extra_columns,
                generator=numpy_generator,
                in_memory=self._stage == "train" and self._in_memory,
                instance_segmentation_target_column=instance_segmentation_target_column,
                invalid_instance_id=invalid_instance_id,
                unlabeled_instance_id=unlabeled_instance_id,
                mask_column=mask_column,
                max_points_per_tile=self._max_points_per_tile,
                overwrite_cache=overwrite_cache,
                return_not_selected_points=self._stage != "train",
                semantic_segmentation_target_column=semantic_segmentation_target_column,
                transforms=transform_objects,
                **dataset_kwargs,
            )

        query_point_candidates = xyz
        if self._stage != "train" and mask_column is not None:
            # outside of training, query points are only created for tiles containing model input points in their
            # center region, which ensures that no empty tiles are produced
            query_point_candidates = xyz[point_cloud[mask_column].to_numpy(dtype=bool)]

        tile_indices, query_points, _ = tile_point_cloud(
            query_point_candidates,
            input_tile_width,
            dim=2,
            point_origin=dataset.tile_origin,
            stride=input_tile_stride if self._stage != "train" else None,
            return_points_per_tile=False,
        )

        num_samples = len(tile_indices)  # in all stages make number of samples based on input tile width

        class_distributions_per_tile = None
        aggr_class_distributions_per_tile: Optional[Dict[str, npt.NDArray]] = None

        if self._stage == "train":  # pylint: disable=too-many-nested-blocks
            tile_indices, query_points, point_indices_per_tile = tile_point_cloud(
                xyz,
                self._sampling_tile_width,
                dim=2,
                point_origin=dataset.tile_origin,
                return_points_per_tile=self._task in ["semantic_segmentation", "panoptic_segmentation"],
            )

            if self._task in ["semantic_segmentation", "panoptic_segmentation"]:
                point_indices_per_tile = cast(List[npt.NDArray], point_indices_per_tile)
                if self._has_heterogenous_labels:
                    class_distributions_per_tile = {}

                    if self._sampling_class_weight != "unweighted":
                        aggr_class_distributions_per_tile = {}
                    else:
                        aggr_class_distributions_per_tile = None

                    for labeling_type, label_remapper in cast(Dict[str, RemapClasses], self._label_remappers).items():
                        labeling_types = cast(Dict[str, str], labeling_types)

                        num_classes = len(label_remapper.class_to_id())
                        num_tiles = len(point_indices_per_tile)
                        class_distribution_per_tile = np.zeros((num_tiles, num_classes), dtype=np.float64)

                        if aggr_class_distributions_per_tile is not None:
                            aggr_class_distribution_per_tile = np.zeros((num_tiles, num_classes), dtype=np.float64)

                        for tile_idx, point_indices in enumerate(point_indices_per_tile):
                            tile_semantic_labels = cast(npt.NDArray, semantic_labels)[point_indices]
                            if self._unlabeled_class_id is not None:
                                tile_semantic_labels = tile_semantic_labels[
                                    tile_semantic_labels != self._unlabeled_class_id
                                ]

                            if labeling_type == labeling_types[file_id]:
                                class_distribution_per_tile[tile_idx] = np.bincount(
                                    tile_semantic_labels, minlength=num_classes
                                )

                            if aggr_class_distributions_per_tile is not None:
                                remapped_semantic_labels = label_remapper(
                                    tile_semantic_labels,
                                    labeling_types[file_id],
                                    allow_partial_labels=self._allow_partial_labels,
                                )
                                remapped_semantic_labels = remapped_semantic_labels[
                                    remapped_semantic_labels != self._unlabeled_class_id
                                ]

                                aggr_class_distribution_per_tile[tile_idx] = np.bincount(
                                    remapped_semantic_labels, minlength=num_classes
                                )

                        class_distributions_per_tile[labeling_type] = class_distribution_per_tile
                        if aggr_class_distributions_per_tile is not None:
                            aggr_class_distributions_per_tile[labeling_type] = aggr_class_distribution_per_tile
                else:
                    num_classes = len(cast(npt.NDArray, self._class_distribution))

                    class_distribution_per_tile = np.zeros((len(point_indices_per_tile), num_classes), dtype=np.float64)

                    for tile_idx, point_indices in enumerate(point_indices_per_tile):
                        tile_semantic_labels = cast(npt.NDArray, semantic_labels)[point_indices]
                        if self._unlabeled_class_id is not None:
                            tile_semantic_labels = tile_semantic_labels[
                                tile_semantic_labels != self._unlabeled_class_id
                            ]

                        class_distribution_per_tile[tile_idx] = np.bincount(tile_semantic_labels, minlength=num_classes)

                    class_distributions_per_tile = {"full": class_distribution_per_tile}

        return dataset, num_samples, query_points, class_distributions_per_tile, aggr_class_distributions_per_tile

    def _compute_sampling_tile_weights_heterogenous_labels(  # pylint: disable=too-many-locals
        self,
        global_class_distribution_per_labeling_type: Dict[str, npt.NDArray],
        sampling_tile_class_counts_per_labeling_type: Dict[str, npt.NDArray],
        aggr_sampling_tile_class_counts_per_labeling_type: Optional[Dict[str, npt.NDArray]],
        sampling_weight_per_labeling_type: Dict[str, float],
    ) -> Tuple[npt.NDArray, Dict[str, npt.NDArray]]:
        """
        Computes sampling weights for query tiles when the wrapped datasets use heterogenous semantic labels.

        If class-weighted sampling is enabled, the method computes per-class sampling weights based on the global class
        distribution. Then, it computes per-labeling-type sampling weights for each tile from the aggregated class
        counts of each tile. The per-labeling-type weights are then combined with
        :code:`sampling_weight_per_labeling_type` and normalized to obtain the final tile sampling weights. If sampling
        is unweighted, all tiles receive equal sampling weight.

        The returned expected class distributions are computed in the native class space of each labeling type using the
        tile sampling weights and the per-tile class counts. They are normalized jointly across all classes of all
        labeling types, so the sum over all returned arrays is 1.

        Args:
            global_class_distribution_per_labeling_type: Mapping from labeling type IDs to the corresponding semantic
                class distributions over the full dataset.
            sampling_tile_class_counts_per_labeling_type: Mapping from labeling type IDs to per-tile class counts in
                the native label space of the respective tile (each tile contributes its points only to the class counts
                of a single labeling type).
            aggr_sampling_tile_class_counts_per_labeling_type: Mapping from labeling type IDs to per-tile class counts
                after remapping their labels to each labeling type (each tile contributes its points to the class
                counts of all compatible labeling types). Only required if
                :code:`self._sampling_class_weight != "unweighted"`.
            sampling_weight_per_labeling_type: Relative contribution of each labeling type to the final sampling
                weights. Only required if :code:`self._sampling_class_weight != "unweighted"`.

        Returns:
            A tuple with the following elements:
            - :code:`sampling_tile_weights`: Normalized sampling weight for each sampling tile.
            - :code:`expected_class_distributions`: Dictionary mapping each labeling type ID to the expected global
              class fractions after sampling tiles according to :code:`sampling_tile_weights`. The class distribution is
              not aggregated, i.e., points are only counted for their native labeling type. Across all classes of all
              labeling types, the returned values sum to 1.
        """
        num_tiles = len(list(sampling_tile_class_counts_per_labeling_type.values())[0])

        if self._sampling_class_weight != "unweighted":
            sampling_tile_weights = np.zeros(num_tiles, dtype=np.float64)
            for labeling_type, label_remapper in cast(Dict[str, RemapClasses], self._label_remappers).items():
                global_class_distribution = label_remapper.aggregate_class_distributions(
                    cast(dict, global_class_distribution_per_labeling_type),
                    allow_partial_labels=self._allow_partial_labels,
                )
                class_weights = sampling_class_weights(
                    self._sampling_class_weight,
                    global_class_distribution,
                )

                aggr_sampling_tile_class_counts = cast(
                    Dict[str, npt.NDArray], aggr_sampling_tile_class_counts_per_labeling_type
                )[labeling_type]

                aggr_sampling_tile_class_count_sums = aggr_sampling_tile_class_counts.sum(axis=-1, keepdims=True)
                aggr_sampling_tile_class_fractions = np.divide(
                    aggr_sampling_tile_class_counts,
                    aggr_sampling_tile_class_count_sums,
                    out=np.zeros_like(aggr_sampling_tile_class_counts, dtype=np.float64),
                    where=aggr_sampling_tile_class_count_sums > 0,
                )

                sampling_tile_weights_for_labeling_type = (aggr_sampling_tile_class_fractions * class_weights).sum(
                    axis=-1
                )

                sampling_tile_weight_sum = sampling_tile_weights_for_labeling_type.sum()
                sampling_tile_weights_for_labeling_type = np.divide(
                    sampling_tile_weights_for_labeling_type,
                    sampling_tile_weight_sum,
                    out=np.zeros_like(sampling_tile_weights_for_labeling_type, dtype=np.float64),
                    where=sampling_tile_weight_sum > 0,
                )

                sampling_tile_weights += (
                    sampling_tile_weights_for_labeling_type * sampling_weight_per_labeling_type[labeling_type]
                )
        else:
            sampling_tile_weights = np.ones(num_tiles, dtype=np.float64)

        sampling_tile_weight_sum = sampling_tile_weights.sum()
        if sampling_tile_weight_sum <= 0:
            raise ValueError("No sampling tile has a positive weight.")
        sampling_tile_weights = sampling_tile_weights / sampling_tile_weight_sum

        expected_class_distributions = {}
        total_weight = 0.0

        for labeling_type, label_remapper in cast(Dict[str, RemapClasses], self._label_remappers).items():
            expected_class_distribution = (
                sampling_tile_class_counts_per_labeling_type[labeling_type] * sampling_tile_weights.reshape(-1, 1)
            ).sum(axis=0)
            total_weight += expected_class_distribution.sum()

            expected_class_distributions[labeling_type] = expected_class_distribution

        for labeling_type, expected_class_distribution in expected_class_distributions.items():
            expected_class_distributions[labeling_type] = expected_class_distribution / total_weight

        return sampling_tile_weights, expected_class_distributions

    def _compute_sampling_tile_weights_uniform_labels(
        self, global_class_distribution: npt.NDArray, class_distribution_per_tile
    ):
        """
        Computes sampling weights for query tiles when all datasets share the same semantic label space.

        The method derives per-class sampling weights from the global class distribution and assigns each tile a
        sampling weight proportional to the average sampling weights of its points. Then, it computes the expected class
        distribution after sampling with these probabilities.

        Args:
            global_class_distribution: Global semantic class distribution over the full dataset.
            class_distribution_per_tile: Per-tile semantic class counts.

        Returns:
            A tuple with the following elements:
            - :code:`sampling_tile_weights`: Normalized sampling probability for each query tile.
            - :code:`expected_class_distributions`: Dictionary containing the expected class distribution under the key
              :code:`"full"` after sampling according to :code:`sampling_tile_weights`.

        Raises:
            ValueError: If no sampling tile contains labeled points.
        """
        class_weights = sampling_class_weights(
            self._sampling_class_weight,
            global_class_distribution,
        )

        # tiles that only contain unlabeled points have no labeled points and therefore receive a weight of zero
        class_distribution_per_tile_sums = class_distribution_per_tile.sum(axis=-1, keepdims=True)
        class_fractions_per_tile = np.divide(
            class_distribution_per_tile,
            class_distribution_per_tile_sums,
            out=np.zeros_like(class_distribution_per_tile, dtype=np.float64),
            where=class_distribution_per_tile_sums > 0,
        )

        sampling_tile_weights = (class_fractions_per_tile * class_weights).sum(axis=-1)

        sampling_tile_weight_sum = sampling_tile_weights.sum()
        if sampling_tile_weight_sum <= 0:
            raise ValueError("No sampling tile has a positive weight.")
        sampling_tile_weights = sampling_tile_weights / sampling_tile_weight_sum

        expected_class_distribution = (class_distribution_per_tile * sampling_tile_weights.reshape(-1, 1)).sum(axis=0)

        expected_class_distribution = expected_class_distribution / expected_class_distribution.sum()

        return sampling_tile_weights, {"full": expected_class_distribution}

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
            if self._sampling_mode == "random":
                if self._sampling_class_weight != "unweighted":
                    sampler = WeightedRandomSampler(
                        self._sampling_tile_weights,  # type: ignore[arg-type]
                        # add some additional samples since some samples may be empty (those are skipped) and the
                        # final control over the number of samples lies in the VariablePointCloudLoader
                        num_samples=self._num_samples + int(np.ceil(self._num_samples / 3)),
                        replacement=True,
                        generator=torch_generator,
                    )
                else:
                    sampler = RandomSampler(
                        np.arange(len(self._query_points), dtype=np.int64),
                        num_samples=self._num_samples + int(np.ceil(self._num_samples / 3)),
                        replacement=True,
                        generator=torch_generator,
                    )
            else:  # sampling_mode == "regular"
                if self._sampling_class_weight != "unweighted":
                    class_weights = self._sampling_tile_weights
                else:
                    class_weights = None
                sampler = RegularSampler(
                    points=self._offset_query_points,  # type: ignore[arg-type]
                    # add some additional samples since some samples may be empty (those are skipped) and the
                    # final control over the number of samples lies in the VariablePointCloudLoader
                    num_samples=self._num_samples + int(np.ceil(self._num_samples / 3)),
                    radius=self._sampling_radius,
                    point_weights=class_weights,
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

        Also, if :code:`self._stage` != :code:`"train"`, unloads the tiles of the previously used dataset when the
        requested query point belongs to a different dataset than the previous one requested in the same process, and,
        if :code:`self._in_memory` is :code:`True`, loads all internal point cloud tiles of the new dataset into memory.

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
            RuntimeError: If :code:`self._stage` != :code:`"train"`, :code:`task` != :code:`"unsupervised_pretraining"`,
                and the requested tile does not contain any model input points. This should not occur, since outside of
                training, query points are only created for tiles containing model input points in their center region.
        """

        if index < 0 or index >= len(self._query_points):
            raise KeyError(f"Index is out of range [0, number of query points), got {index}.")

        dataset_idx = int(np.argmax(self._dataset_end_indices > index))
        if self._stage != "train" and dataset_idx != self._active_dataset_idx:
            # outside of training, the point clouds are processed sequentially, so each process (i.e., each data
            # loading worker, which has its own copy of the datasets) only needs to keep the tiles of the point cloud
            # it currently processes. When switching to the next point cloud, the previous one is unloaded, which also
            # closes its HDF5 tile cache handle. This is tracked per process, since with multiple workers, the query
            # points of a point cloud are distributed across the workers.
            if self._active_dataset_idx is not None:
                self._datasets[self._active_dataset_idx].unload_tiles()
            if self._in_memory:
                self._datasets[dataset_idx].load_tiles()
            self._active_dataset_idx = dataset_idx

        query_point = self._query_points[index]
        if self._apply_random_shift:
            offset = self._generator.uniform(-self._max_shift, self._max_shift, query_point.shape)
            query_point = query_point + offset

        tile = self._datasets[dataset_idx][query_point]

        if self._stage != "train" and self._task != "unsupervised_pretraining" and len(tile["points"]) == 0:
            raise RuntimeError(
                f"Tile at query point {query_point.tolist()} of point cloud '{self._datasets[dataset_idx].dataset_id}' "
                "does not contain any model input points."
            )

        tile["is_last_tile_of_dataset"] = np.asarray([index == self._dataset_end_indices[dataset_idx] - 1], dtype=bool)

        return tile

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

    def semantic_class_distribution(self) -> Optional[Dict[str, npt.NDArray]]:
        r"""
        Returns the expected frequency distribution of semantic classes across the training samples provided by this
        loader. The returned class distribution is computed based on :code:`sampling_mode` and
        :code:`sampling_class_weight` (constructor arguments) and the exact distribution may slightly differ from the
        expected distribution.

        If heterogenous labels are used, each key of the returned dictionary is a labeling type ID and the values are
        the global fractions of the classes in that labeling type. To avoid double counting, each point is only counted
        for its native labeling type, although its labeling type may be compatible with other labeling types. The
        returned values are normalized jointly, so that the values for all classes of all labeling types sum up to 1.

        If uniformly labeled data are used, the returned dictionary has a single key :code:`"full"`, corresponding to
        the expected global class distribution.

        If :code:`stage` is not :code:`train` or :code:`task` is not :code:`"semantic_segmentation"` or
        :code:`"panoptic_segmentation"`, :code:`None` is returned since no class distribution is computed in that case.

        Shape:
            - Output: The values of the dictionary have shape :math:`(C_i)`

              | where
              |
              | :math:`C_i` = number of classes for labeling type i
        """

        return self._expected_class_distributions

    def dataset_size(self, dataset_id: str) -> Optional[int]:
        """
        Returns the size of a given dataset, if it exists.

        Args:
            dataset_id: ID of the dataset whose size should be returned.

        Returns:
            Number of points in the dataset, or :code`None`, if the dataset does not exist.
        """

        return self._dataset_sizes.get(dataset_id)
