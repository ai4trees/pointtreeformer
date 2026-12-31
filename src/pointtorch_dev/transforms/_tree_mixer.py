"""Probabilistic and configurable replacement of individual tree instances with instances across a whole dataset."""

__all__ = ["TreeMixer"]

from typing import cast, Dict, List, Literal, Optional, Tuple, TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy
from scipy.spatial import KDTree

from pointtorch import PointCloud
from pointtorch.operations.numpy import make_labels_consecutive
from pointtorch.operations.numpy import voxel_downsampling
from ._random_rotate import RandomRotate
from ._remap_classes import RemapClasses

if TYPE_CHECKING:  # avoid ImportError due to circular import (PanopticSegmentationDataset also needs transform classes)
    from pointtorch_dev.dataloading import PanopticSegmentationDataset


class TreeMixer:  # pylint: disable=too-many-instance-attributes
    """
    Probabilistically replaces individual tree instances of a given point cloud with instances from a global pool, which
    come from a prespecified list of :code:`PanopticSegmentationDataset` objects. This transformation can be constrained
    by replacement probability, replacement shape similarity and further configurable parameters and may be used for
    data augmentation. The transform is inspired by the TreeMix approach proposed in `Xiang, Binbin, et al. "Automated \
    Forest Inventory: Analysis of High-Density Airborne LiDAR Point Clouds With 3D Deep Learning." Remote Sensing of \
    Environment 305 (2024): 114078. <https://doi.org/10.1016/j.rse.2024.114078>.`__

    When applying a TreeMixer to a dataset with heterogenous semantic segmentation labels, the semantic segmentation
    labels of the inserted tree instances are remapped to the labeling type of the target point cloud if possible.

    Args:
        generator: Numpy generator to be used for random number generation. Defaults to :code:`None`, which means that
            the default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to :code:`False`.
        instance_id_column: Name of the column containing instance IDs. Defaults to :code:`"instance_id"`.
        invalid_instance_id: ID assigned to points not belonging to any instance. Must be smaller than all valid
            instance IDs and the valid instance IDs must be consecutive starting with :code:`invalid_instance_id + 1`.
            Defaults to `-1`. This must hold true for all datasets provided to the mixer object via :code:set_datasets:.
        unlabeled_instance_id: ID assigned to points without instance labels. These points are not sampled as
            replacement candidates. Defaults to :code:`None`.
        max_num_replacements_per_input: Maximum number of instance replacements per call. Defaults to :code:`None`,
            which means that every input instance is allowed to be replaced. If more instances have been sampled to be
            replaced than allowed by this parameter, a random selection of these instances is selected for replacement.
        max_shape_deviation_to_replaced_instance: Maximum shape deviation of an instance to the instance to be replaced
            in order to be a replacement candidate. If :code:`None`, any shape is allowed and the replacement instance
            is sampled across the whole global instance pool. If specified, candidates must have a shape (in both width
            and height) that lies inside `1 -` :code:`max_shape_deviation_to_replaced_instance` times the shape of the
            instance to be replaced and `1 +` :code:`max_shape_deviation_to_replaced_instance` times the shape. The
            replacement instance is then sampled from the list of candidates, which at least always includes the
            instance to be replaced itself. Defaults to :code:`None`.
        randomly_rotate_replacements: Whether to rotate replacements about a random angle around the z-axis. For
            efficiency, the same angle is applied to all replacements, which - if the mixing is called multiple times -
            should not reduce the overall data variety. Defaults to :code:`True`.
        reduce_overlaps_with_elastic_distortion: Whether inserted instances should be elastically distorted
            away from voxels that are occupied by neighboring instances. Defaults to :code:`False`.
        max_overlap: Maximum allowed overlap ratio between an inserted instance and the surrounding context.
            Overlap is computed as the fraction of inserted points whose nearest context point lies within
            :code:`max_dist_overlap`. If :code:`None`, no overlap-based filtering is applied. Defaults to
            :code:`None`.
        max_dist_overlap: Distance threshold used for the overlap check between inserted instances and surrounding
            context. Defaults to :code:`0.5`.
        overlap_rejection_policy: Behavior when a sampled replacement exceeds :code:`max_overlap`.
            :code:`"keep_replaced"` keeps the original instance by canceling that replacement.
            :code:`"leave_empty"` removes the original instance and inserts nothing, matching the original
            ForAINet behavior. Defaults to :code:`"keep_replaced"`.
        inserted_tree_voxel_size: Optional voxel size used to downsample transformed replacement trees before overlap
            handling and insertion. If :code:`None`, no downsampling is applied. Defaults to :code:`None`.
        inserted_tree_point_aggregation: Point aggregation mode used when downsampling replacement trees. Defaults to
            :code:`"random"`.
        elastic_distortion_voxel_size: Voxel size used to detect overlaps and build the elastic distortion grid.
            Defaults to :code:`0.5`.
        elastic_distortion_margin: Padding around inserted trees for the elastic distortion grid. Defaults to
            :code:`1.0`.
        elastic_distortion_max_offset: Maximum offset magnitude applied to any replacement point by elastic distortion.
            Defaults to :code:`1.0`.
        elastic_distortion_num_smoothing_iterations: Number of smoothing iterations applied to the elastic -distortion
            grid. Defaults to :code:`2`.
        elastic_distortion_max_grid_cells: Maximum number of cells allowed in the elastic distortion grid. If the
            local grid would be larger, elastic distortion is skipped. Defaults to :code:`2000000`.
        replace_probability_per_instance: Probability that any given instance will be replaced. Defaults to `0.1`.
        rescale_to_replaced_instance: Whether to rescale replacement instances to match the replaced instance's shape.
            Defaults to :code:`True`.
        allow_partial_labels: Whether partial semantic label remappings are allowed when using datasets with
            heterogenous semantic segmentation labels. If :code:`False` and a source labeling type cannot be fully
            remapped to the target label space, all semantic labels of the replacement instance are set to the
            unlabeled class ID. Defaults to :code:`True`.
        id_to_class: Mapping from semantic class IDs to class names for the most detailed label space. Must be
            provided together with :code:`class_aggregation_per_labeling_type`,
            :code:`class_to_id_per_labeling_type`, and :code:`unlabeled_class_id` when using datasets with
            heterogenous semantic segmentation labels. Defaults to :code:`None`.
        class_aggregation_per_labeling_type: Mapping from labeling type IDs to the corresponding target class
            aggregations. Each class aggregation is represented as a dictionary that maps target class names to lists
            of aggregated, detailed class names. Must be provided when using datasets with heterogenous semantic
            segmentation labels. Defaults to :code:`None`.
        class_to_id_per_labeling_type: Mapping from labeling type IDs to the corresponding class-name-to-class-ID
            mappings. Must be provided when using datasets with heterogenous semantic segmentation labels. Defaults to
            :code:`None`.
        unlabeled_class_id: Semantic class ID assigned to labels that cannot be remapped when using datasets with
            heterogenous semantic segmentation labels. Must be provided when using datasets with heterogenous semantic
            segmentation labels. Defaults to :code:`None`.
        semantic_segmentation_target_column: Name of the semantic segmentation label column whose values are to be
            remapped when mixing instances across datasets with heterogenous semantic segmentation labels. Defaults to
            :code:`"classification"`.


    Raises:
        ValueError:
            | If :code:`max_num_replacements_per_input` is specified, but negative.
            | If :code:`max_shape_deviation_to_replaced_instance` is specified, but negative.
            | If :code:`max_overlap` is specified, but not in [0, 1].
            | If :code:`max_dist_overlap` is not positive.
            | If :code:`overlap_rejection_policy` is invalid.
            | If :code:`inserted_tree_voxel_size` is specified, but not positive.
            | If :code:`inserted_tree_point_aggregation` is invalid.
            | If an elastic distortion parameter is invalid.
            | If :code:`replace_probability_per_instance` is not in [0, 1].
            | If only a subset of the heterogenous-label remapping arguments is provided.

    Attributes:
        generator: Numpy random generator used for probabilistic operations.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals, too-many-statements, too-many-branches
        self,
        *,
        generator: Optional[np.random.Generator] = None,
        inplace: bool = False,
        instance_id_column: str = "instance_id",
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        max_num_replacements_per_input: Optional[int] = None,
        max_shape_deviation_to_replaced_instance: Optional[float] = None,
        randomly_rotate_replacements: bool = True,
        reduce_overlaps_with_elastic_distortion: bool = False,
        max_overlap: Optional[float] = None,
        max_dist_overlap: float = 0.5,
        overlap_rejection_policy: str = "keep_replaced",
        inserted_tree_voxel_size: Optional[float] = None,
        inserted_tree_point_aggregation: Literal["nearest_neighbor", "random"] = "random",
        elastic_distortion_voxel_size: float = 0.5,
        elastic_distortion_margin: float = 1.0,
        elastic_distortion_max_offset: float = 1.0,
        elastic_distortion_z_scale: float = 0.25,
        elastic_distortion_num_smoothing_iterations: int = 2,
        elastic_distortion_max_grid_cells: int = 2_000_000,
        replace_probability_per_instance: float = 0.1,
        rescale_to_replaced_instance: bool = True,
        allow_partial_labels: bool = True,
        id_to_class: Optional[Dict[int, str]] = None,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        unlabeled_class_id: Optional[int] = None,
        semantic_segmentation_target_column: str = "classification",
    ):
        if max_num_replacements_per_input is not None and max_num_replacements_per_input < 0:
            raise ValueError(
                f"If specified, 'max_num_replacements_per_input' must be non-negative: "
                f"{max_num_replacements_per_input}."
            )

        if max_shape_deviation_to_replaced_instance is not None and max_shape_deviation_to_replaced_instance < 0:
            raise ValueError(
                f"If specified, 'max_shape_deviation_to_replaced_instance' must be non-negative: "
                f"{max_shape_deviation_to_replaced_instance}."
            )

        if max_overlap is not None and not 0 <= max_overlap <= 1:
            raise ValueError(f"If specified, 'max_overlap' must be in [0, 1]: {max_overlap}.")

        if max_dist_overlap <= 0:
            raise ValueError("'max_dist_overlap' must be larger than 0.")

        if overlap_rejection_policy not in ["keep_replaced", "leave_empty"]:
            raise ValueError(
                "'overlap_rejection_policy' must be one of ['keep_replaced', 'leave_empty']:"
                f" {overlap_rejection_policy}."
            )

        if inserted_tree_voxel_size is not None and inserted_tree_voxel_size <= 0:
            raise ValueError("'inserted_tree_voxel_size' must be larger than 0.")

        if inserted_tree_point_aggregation not in ["nearest_neighbor", "random"]:
            raise ValueError(
                "'inserted_tree_point_aggregation' must be one of ['nearest_neighbor', 'random']:"
                f" {inserted_tree_point_aggregation}."
            )

        if not 0 <= replace_probability_per_instance <= 1:
            raise ValueError(
                f"'replace_probability_per_instance' must be in [0, 1]: {replace_probability_per_instance}."
            )

        if elastic_distortion_voxel_size <= 0:
            raise ValueError("'elastic_distortion_voxel_size' must be larger than 0.")

        if elastic_distortion_margin < 0:
            raise ValueError("'elastic_distortion_margin' must be non-negative.")

        if elastic_distortion_max_offset < 0:
            raise ValueError("'elastic_distortion_max_offset' must be non-negative.")

        if elastic_distortion_z_scale < 0:
            raise ValueError("'elastic_distortion_z_scale' must be non-negative.")

        if elastic_distortion_num_smoothing_iterations < 0:
            raise ValueError("'elastic_distortion_num_smoothing_iterations' must be non-negative.")

        if elastic_distortion_max_grid_cells <= 0:
            raise ValueError("'elastic_distortion_max_grid_cells' must be larger than 0.")

        self._instance_id_column = instance_id_column
        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._start_instance_id = invalid_instance_id + 1

        self._max_num_replacements_per_input = max_num_replacements_per_input
        self._max_shape_deviation_to_replaced_instance = max_shape_deviation_to_replaced_instance
        self._randomly_rotate_replacements = randomly_rotate_replacements
        self._reduce_overlaps_with_elastic_distortion = reduce_overlaps_with_elastic_distortion
        self._max_overlap = max_overlap
        self._max_dist_overlap = max_dist_overlap
        self._overlap_rejection_policy = overlap_rejection_policy
        self._inserted_tree_voxel_size = inserted_tree_voxel_size
        self._inserted_tree_point_aggregation = inserted_tree_point_aggregation
        self._elastic_distortion_voxel_size = elastic_distortion_voxel_size
        self._elastic_distortion_margin = elastic_distortion_margin
        self._elastic_distortion_max_offset = elastic_distortion_max_offset
        self._elastic_distortion_num_smoothing_iterations = elastic_distortion_num_smoothing_iterations
        self._elastic_distortion_max_grid_cells = elastic_distortion_max_grid_cells
        self._replace_probability_per_instance = replace_probability_per_instance
        self._rescale_to_replaced_instance = rescale_to_replaced_instance
        self.generator = np.random.default_rng() if generator is None else generator
        self._inplace = inplace

        self._return_immediately = True
        self._datasets: List["PanopticSegmentationDataset"] = []
        self._dataset_ids: List[str] = []
        self._dataset_start_indices: npt.NDArray = np.empty(0, dtype=np.int64)
        self._dataset_end_indices: npt.NDArray = np.empty(0, dtype=np.int64)
        self._instance_sizes: npt.NDArray = np.empty((0,))
        self._instance_origins: npt.NDArray = np.empty((0, 3))
        self._instance_shapes: npt.NDArray = np.empty((0, 2))
        self._labeling_types: Optional[List[str]] = None

        self._allow_partial_labels = allow_partial_labels
        self._semantic_segmentation_target_column = semantic_segmentation_target_column
        self._label_remappers = self._create_label_remappers(
            id_to_class=id_to_class,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=unlabeled_class_id,
        )

    def _create_label_remappers(
        self,
        id_to_class: Optional[Dict[int, str]] = None,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        unlabeled_class_id: Optional[int] = None,
    ) -> Optional[Dict[str, RemapClasses]]:
        """
        Creates one :code:`RemapClasses` transform per labeling type for datasets with heterogenous semantic labels.

        The returned transforms remap the class IDs of each labeling type to the respective target labeling type. Labels
        that are not compatible with the target labeling type are set to :code:`unlabeled_class_id`.

        Args:
            id_to_class: Mapping from class IDs to class names for the most detailed label space.
            class_aggregation_per_labeling_type: Mapping from labeling type IDs to the corresponding class aggregation.
                Each class aggregation is defined by a dictionary mapping the class names to lists of the
                names of the detailed classes to be aggregated.
            class_to_id_per_labeling_type: Mapping from labeling type IDs to their class-to-ID mappings.
            unlabeled_class_id: Class ID that is assigned to unlabeled points.

        Returns:
            Dictionary mapping each labeling type ID to a configured :code:`RemapClasses` transform.
        """

        args = {
            "id_to_class": id_to_class,
            "class_aggregation_per_labeling_type": class_aggregation_per_labeling_type,
            "class_to_id_per_labeling_type": class_to_id_per_labeling_type,
            "unlabeled_class_id": unlabeled_class_id,
        }
        arg_is_none = [arg is None for arg in args.values()]

        if all(arg_is_none):
            return None

        if any(arg_is_none) and not all(arg_is_none):
            missing_args = [arg_name for arg_idx, arg_name in enumerate(args) if arg_is_none[arg_idx]]
            raise ValueError(
                f"The following arguments must be provided when using heterogenous labels: {missing_args}."
            )

        id_to_class = cast(Dict[int, str], id_to_class)
        unlabeled_class_id = cast(int, unlabeled_class_id)
        class_to_id_per_labeling_type = cast(Dict[str, Dict[str, int]], class_to_id_per_labeling_type)
        class_aggregation_per_labeling_type = cast(Dict[str, Dict[str, List[str]]], class_aggregation_per_labeling_type)

        full_class_to_id = {class_name: class_id for class_id, class_name in id_to_class.items()}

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

    def set_datasets(self, datasets: List["PanopticSegmentationDataset"], labeling_types: Optional[List[str]] = None):
        """
        Registers datasets that provide instances for mixing. This method must be called before using the
        :code:`TreeMixer` in order to apply the transformation. It collects instance metadata from all provided datasets
        and builds a global instance pool for sampling replacements. If no dataset contains a valid instance, the
        transformation always leaves the input unchanged. All point clouds wrapped by the provided datasets need to
        contain the same columns. Each call of this method overrides the previous datasets and global instance pool.

        Args:
            datasets: List of :code:`PanopticSegmentationDataset` objects that will provide instances for mixing.
            labeling_types: Labeling type of each dataset. Must be provided when using datasets with heterogenous
                semantic segmentation labels. Defaults to :code:`None`.

        Raises:
            ValueError: If the tree mixer is configured to handle heterogenous semantic segmentation labels but
                :code:`labeling_types` is :code:`None`.
            ValueError: If :code:`datasets` and :code:`labeling_types` have different lengths.
        """

        instance_data = [dataset.instance_data() for dataset in datasets]
        has_instances_mask = [origins is not None for (origins, _, _) in instance_data]

        self._return_immediately = len(datasets) == 0 or sum(has_instances_mask) == 0
        if self._return_immediately:
            return

        if self._label_remappers is not None and labeling_types is None:
            raise ValueError(
                "Labeling types must be provided when applying a TreeMixer to data with heterogenous "
                + "semantic segmentation labels."
            )

        if labeling_types is not None and len(labeling_types) != len(datasets):
            raise ValueError("If specified, exactly one labeling type must be provided for each dataset.")

        filtered_instance_data: List[Tuple[npt.NDArray, npt.NDArray, npt.NDArray]] = []
        for (origins, shapes, sizes), use in zip(instance_data, has_instances_mask):
            if use:
                assert origins is not None and shapes is not None and sizes is not None
                filtered_instance_data.append((origins, shapes, sizes))
        self._datasets = [dataset for dataset, use in zip(datasets, has_instances_mask) if use]
        self._dataset_ids = [dataset.dataset_id for dataset in self._datasets]
        num_instances_per_dataset = np.array(
            [len(origins) for (origins, _, _) in filtered_instance_data], dtype=np.int64
        )
        self._dataset_end_indices = np.cumsum(num_instances_per_dataset)
        self._dataset_start_indices = np.concatenate((np.array([0], dtype=np.int64), self._dataset_end_indices[:-1]))
        self._instance_sizes = np.concatenate([sizes for (_, _, sizes) in filtered_instance_data], axis=0)
        self._instance_origins = np.concatenate([origins for (origins, _, _) in filtered_instance_data], axis=0)
        self._instance_shapes = np.concatenate([shapes for (_, shapes, _) in filtered_instance_data], axis=0)
        if labeling_types is not None:
            self._labeling_types = [
                labeling_type for labeling_type, use in zip(labeling_types, has_instances_mask) if use
            ]
        else:
            self._labeling_types = None

    def _sample_switch_out_indices(self, point_cloud: PointCloud) -> npt.NDArray:
        r"""
        Randomly samples instances from the input point cloud to be replaced.

        Args:
            point_cloud: The input point cloud containing instances to potentially replace.

        Returns:
            Array of local instance indices selected for replacement, which can be empty.

        Shape:
            - Output: :math:`(I)`

            | where
            |
            | :math:`I` = number of instances to replace
        """

        unique_instance_ids = np.unique(point_cloud[self._instance_id_column], sorted=False)
        unique_instance_ids = unique_instance_ids[unique_instance_ids != self._invalid_instance_id]
        if self._unlabeled_instance_id is not None:
            unique_instance_ids = unique_instance_ids[unique_instance_ids != self._unlabeled_instance_id]
        num_instances = len(unique_instance_ids)

        switch_out: npt.NDArray = self.generator.random(num_instances) < self._replace_probability_per_instance
        switch_out_ids = unique_instance_ids[np.flatnonzero(switch_out)]
        switch_out_indices = switch_out_ids - self._start_instance_id

        if self._max_num_replacements_per_input is not None and switch_out.sum() > self._max_num_replacements_per_input:
            switch_out_indices = self.generator.permutation(switch_out_indices)[: self._max_num_replacements_per_input]

        return switch_out_indices

    def _sample_switch_in_global_indices(self, switch_out_global_indices: npt.NDArray) -> npt.NDArray:
        r"""
        Samples replacement instances from candidates of the global instance pool.

        Args:
            switch_out_global_indices: Global indices of instances to be replaced.

        Returns:
            Global indices of replacement instances.

        Shape:
            - switch_out_global_indices: :math:`(I)`
            - Output: :math:`(I)`

            | where
            |
            | :math:`I` = number of instances to replace and replacement instances
        """

        if self._max_shape_deviation_to_replaced_instance is None:
            switch_in_global_indices = self.generator.integers(
                len(self._instance_origins), size=len(switch_out_global_indices)
            )
        else:
            shape_bounds = [
                (1 - self._max_shape_deviation_to_replaced_instance) * self._instance_shapes[switch_out_global_indices],
                (1 + self._max_shape_deviation_to_replaced_instance) * self._instance_shapes[switch_out_global_indices],
            ]
            switch_in_global_indices = np.array(
                [
                    self.generator.choice(
                        np.flatnonzero(
                            ((lower <= self._instance_shapes) & (self._instance_shapes <= upper)).all(axis=-1)
                        )
                    )
                    for (lower, upper) in zip(shape_bounds[0], shape_bounds[1])
                ]
            )

        return switch_in_global_indices

    def _load_switch_in_instances(  # pylint: disable=too-many-locals
        self, switch_in_global_indices: npt.NDArray, target_dataset_idx: int
    ) -> PointCloud:
        r"""
        Loads the replacement instances from their respective datasets.

        Args:
            switch_in_global_indices: Global indices of the replacement instances.
            target_dataset_idx: Index of the dataset in which the instances will be inserted.

        Returns:
            Point cloud containing all replacement instances concatenated together.

        Shape:
            - switch_in_global_indices: :math:`(I)`

            | where
            |
            | :math:`I` = number of replacement instances
        """

        dataset_contains_switch_in_instances = self._dataset_end_indices > np.expand_dims(
            switch_in_global_indices, axis=1
        )
        switch_in_dataset_indices: npt.NDArray = np.argmax(dataset_contains_switch_in_instances, axis=1)  # (I)

        sorted_switch_in_instances_list: List[PointCloud] = []
        orig_switch_in_order: List[int] = []
        # for efficiency, instances of the same dataset are grouped together in order to avoid redundant loading
        for unique_dataset_idx in np.unique(switch_in_dataset_indices):
            switch_in_mask = cast(npt.NDArray[np.bool_], switch_in_dataset_indices == unique_dataset_idx)
            masked_switch_in_ids = (
                switch_in_global_indices[switch_in_mask] - self._dataset_start_indices[unique_dataset_idx]
            ) + self._start_instance_id
            dataset_switch_in_instances = self._datasets[unique_dataset_idx].get_instances_by_id(masked_switch_in_ids)

            if self._label_remappers is not None:
                # remap semantic segmentation labels to the labeling type used in the point cloud in which the instances
                # will be inserted
                src_labeling_type = cast(List[str], self._labeling_types)[unique_dataset_idx]
                target_labeling_type = cast(List[str], self._labeling_types)[target_dataset_idx]

                if src_labeling_type != target_labeling_type:
                    for switch_in_instance in dataset_switch_in_instances:
                        if self._semantic_segmentation_target_column in switch_in_instance.columns:
                            labels = switch_in_instance[self._semantic_segmentation_target_column].to_numpy()

                            remapped_labels = self._label_remappers[target_labeling_type](
                                labels,
                                labeling_types=src_labeling_type,
                                allow_partial_labels=self._allow_partial_labels,
                            )

                            switch_in_instance[self._semantic_segmentation_target_column] = remapped_labels

            sorted_switch_in_instances_list.extend(dataset_switch_in_instances)
            orig_switch_in_order.extend(np.flatnonzero(switch_in_mask).tolist())

        switch_in_instances_list: List[PointCloud] = []
        for i, idx in enumerate(np.argsort(orig_switch_in_order)):
            switch_in_instance = sorted_switch_in_instances_list[cast(int, idx)]
            switch_in_instance["tmp_instance_id"] = i
            switch_in_instances_list.append(switch_in_instance)
        switch_in_instances = pd.concat(switch_in_instances_list, ignore_index=True)

        return cast(PointCloud, switch_in_instances)

    def _transform_switch_in_instances(
        self,
        switch_in_instances: PointCloud,
        switch_in_global_indices: npt.NDArray,
        switch_out_global_indices: npt.NDArray,
    ) -> PointCloud:
        r"""
        Transforms replacement instances to match the context of replaced instances, which includes optional scaling to
        the replaced instance's shape, an optional random rotation around the z-axis and a translation to the replaced
        instance's origin.

        Args:
            switch_in_instances: Point cloud containing all replacement instances concatenated together.
            switch_in_global_indices: Global indices of replacement instances.
            switch_out_global_indices: Global indices of instances being replaced.

        Returns:
            Transformed replacement instances ready for insertion into the input point cloud.

        Shape:
            - switch_in_global_indices: :math:`(I)`
            - switch_out_global_indices: :math:`(I)`

            | where
            |
            | :math:`I` = number of instances to replace and replacement instances
        """

        switch_in_point_indices = switch_in_instances["tmp_instance_id"]

        switch_in_instances[["x", "y", "z"]] = switch_in_instances.xyz() - (
            self._instance_origins[switch_in_global_indices][switch_in_point_indices]
        )

        if self._rescale_to_replaced_instance:
            # due to the instance origin now being the coordinate origin, reshaping does not change the instance origin
            shape_ratio = self._instance_shapes[switch_out_global_indices] / (
                np.maximum(self._instance_shapes[switch_in_global_indices], 1e-6)
            )
            shape_ratio = np.repeat(shape_ratio, (2, 1), axis=1)  # use width for xy- and height for z-coords
            switch_in_instances[["x", "y", "z"]] = switch_in_instances.xyz() * shape_ratio[switch_in_point_indices]

        if self._randomly_rotate_replacements:
            # due to the instance origin now being the coordinate origin, rotating does not change the instance origin
            rotation = RandomRotate(generator=self.generator, inplace=True)
            switch_in_instances = rotation(switch_in_instances)

        switch_in_instances[["x", "y", "z"]] = switch_in_instances.xyz() + (
            self._instance_origins[switch_out_global_indices][switch_in_point_indices]
        )

        return switch_in_instances

    def _reduce_switch_in_overlaps(  # pylint: disable=too-many-locals
        self, point_cloud_without_switch_out: PointCloud, switch_in_instances: PointCloud
    ) -> PointCloud:
        r"""
        Distorts replacement instances away from occupied context voxels after the replaced instances were removed.

        A local voxel grid is built around the transformed replacement instances. Voxels occupied by context points are
        treated as obstacles. Voxels occupied by replacement trees that collide with obstacles receive an offset to the
        nearest free voxel. The resulting sparse offset field is smoothed and interpolated to obtain the per-point
        offsets.

        Args:
            point_cloud_without_switch_out: Input point cloud after removing the instances that will be replaced.
            switch_in_instances: Transformed replacement instances before insertion.

        Returns:
            Replacement instances with a collision-aware elastic distortion applied.
        """

        if len(point_cloud_without_switch_out) == 0 or len(switch_in_instances) == 0:
            return switch_in_instances

        switch_in_xyz = switch_in_instances.xyz()
        min_xyz = switch_in_xyz.min(axis=0) - self._elastic_distortion_margin
        max_xyz = switch_in_xyz.max(axis=0) + self._elastic_distortion_margin
        voxel_size = self._elastic_distortion_voxel_size
        grid_dimensions = np.floor((max_xyz - min_xyz) / voxel_size).astype(np.int64) + 1

        if np.prod(grid_dimensions, dtype=np.int64) > self._elastic_distortion_max_grid_cells:
            return switch_in_instances

        context_xyz = point_cloud_without_switch_out.xyz()
        context_in_grid = ((context_xyz >= min_xyz) & (context_xyz <= max_xyz)).all(axis=-1)

        if not context_in_grid.any():
            return switch_in_instances

        context_voxel_indices = np.floor((context_xyz[context_in_grid] - min_xyz) / voxel_size).astype(np.int64)
        context_voxel_indices = np.clip(context_voxel_indices, 0, grid_dimensions - 1)

        switch_in_voxel_indices = np.floor((switch_in_xyz - min_xyz) / voxel_size).astype(np.int64)
        switch_in_voxel_indices = np.clip(switch_in_voxel_indices, 0, grid_dimensions - 1)

        occupied_by_context = np.zeros(grid_dimensions, dtype=bool)
        occupied_by_context[tuple(context_voxel_indices.T)] = True

        collides_with_context = occupied_by_context[tuple(switch_in_voxel_indices.T)]

        if not collides_with_context.any() or occupied_by_context.all():
            return switch_in_instances

        # nearest_free_indices has shape (3, D_1, D_2, D_3)
        _, nearest_free_indices = scipy.ndimage.distance_transform_edt(
            occupied_by_context, return_distances=True, return_indices=True
        )

        offset_grid = np.zeros((*grid_dimensions, 3), dtype=np.float32)
        colliding_voxel_indices = switch_in_voxel_indices[collides_with_context]
        unique_colliding_indices = np.unique(colliding_voxel_indices, axis=0)
        nearest_indices = nearest_free_indices[(slice(None), *unique_colliding_indices.T)].T
        offsets = (nearest_indices - unique_colliding_indices).astype(np.float32) * voxel_size
        offset_grid[tuple(unique_colliding_indices.T)] = offsets

        box_blur_x = np.ones((3, 1, 1, 1), dtype=np.float32) / 3.0
        box_blur_y = np.ones((1, 3, 1, 1), dtype=np.float32) / 3.0
        box_blur_z = np.ones((1, 1, 3, 1), dtype=np.float32) / 3.0
        for _ in range(self._elastic_distortion_num_smoothing_iterations):
            offset_grid = scipy.ndimage.convolve(offset_grid, box_blur_x, mode="constant", cval=0.0)
            offset_grid = scipy.ndimage.convolve(offset_grid, box_blur_y, mode="constant", cval=0.0)
            offset_grid = scipy.ndimage.convolve(offset_grid, box_blur_z, mode="constant", cval=0.0)

        # compute per-point offsets by interpolating between the nearest grid cells
        grid_points = [min_xyz[axis] + np.arange(grid_dimensions[axis]) * voxel_size for axis in range(3)]
        interpolator = scipy.interpolate.RegularGridInterpolator(
            grid_points, offset_grid, bounds_error=False, fill_value=0.0
        )
        point_offsets = interpolator(switch_in_xyz)

        offset_norms = np.linalg.norm(point_offsets, axis=1)
        too_large = offset_norms > self._elastic_distortion_max_offset
        if too_large.any():
            # clip too large offsets to maximum magnitude
            rescaling_factors = self._elastic_distortion_max_offset / np.maximum(offset_norms[too_large], 1e-6)
            rescaling_factors = rescaling_factors.reshape(-1, 1)
            point_offsets[too_large] *= rescaling_factors

        switch_in_instances[["x", "y", "z"]] = switch_in_xyz + point_offsets

        return switch_in_instances

    def _downsample_switch_in_instances(self, switch_in_instances: PointCloud) -> PointCloud:
        """
        Optionally voxel-downsamples all transformed replacement instances together.

        Args:
            switch_in_instances: Replacement instances after geometric transformation.

        Returns:
            Downsampled replacement instances if configured, otherwise the original point cloud.
        """

        if self._inserted_tree_voxel_size is None or len(switch_in_instances) == 0:
            return switch_in_instances

        _, kept_indices, _ = voxel_downsampling(
            switch_in_instances[["x", "y", "z"]].to_numpy(),
            self._inserted_tree_voxel_size,
            point_aggregation=self._inserted_tree_point_aggregation,
            preserve_order=True,
        )
        return cast(PointCloud, switch_in_instances.iloc[kept_indices].copy())

    def _calculate_overlap_ratio(self, inserted_xyz: npt.NDArray, context_xyz: npt.NDArray, threshold: float) -> float:
        """
        Computes the fraction of points in one point cloud whose nearest neighbor in another point cloud lies within a
        given distance threshold.

        Args:
            inserted_xyz: Points for which overlap should be evaluated.
            context_xyz: Reference points against which overlap is measured.
            threshold: Maximum distance for a point to be counted as overlapping.

        Returns:
            Overlap ratio in the interval [0, 1].
        """

        if len(inserted_xyz) == 0 or len(context_xyz) == 0:
            return 0.0

        tree = KDTree(context_xyz)
        distances, _ = tree.query(inserted_xyz, k=1, distance_upper_bound=threshold)
        valid_distances = distances != float("inf")
        return np.sum(valid_distances) / float(len(inserted_xyz))

    def _filter_switch_in_instances_by_overlap(
        self,
        point_cloud_without_switch_out: PointCloud,
        switch_in_instances: PointCloud,
        switch_out_ids: npt.NDArray,
        switch_in_global_indices: npt.NDArray,
    ) -> Tuple[PointCloud, npt.NDArray, npt.NDArray, npt.NDArray]:
        """
        Removes replacement instances whose overlap with the surrounding context exceeds the configured threshold.

        Args:
            point_cloud_without_switch_out: Input point cloud after removing the instances that would be replaced.
            switch_in_instances: Replacement instances after all geometric transforms.
            switch_out_ids: Instance IDs to be replaced in the input point cloud.
            switch_in_global_indices: Global indices of the sampled replacement instances.

        Returns:
            Filtered replacement instances, replacement IDs, replacement global indices and the mask of sampled
            replacements that survived the overlap filter.
        """

        if self._max_overlap is None or len(switch_in_instances) == 0 or len(point_cloud_without_switch_out) == 0:
            return (
                switch_in_instances,
                switch_out_ids,
                switch_in_global_indices,
                np.ones(len(switch_out_ids), dtype=bool),
            )

        context_xyz = point_cloud_without_switch_out.xyz()
        keep_instance_mask = np.zeros(len(switch_out_ids), dtype=bool)

        for local_instance_idx in range(len(switch_out_ids)):
            instance_xyz = switch_in_instances.loc[
                switch_in_instances["tmp_instance_id"] == local_instance_idx, ["x", "y", "z"]
            ].to_numpy()
            overlap_ratio = self._calculate_overlap_ratio(instance_xyz, context_xyz, threshold=self._max_dist_overlap)
            keep_instance_mask[local_instance_idx] = overlap_ratio < self._max_overlap

        if keep_instance_mask.all():
            return switch_in_instances, switch_out_ids, switch_in_global_indices, keep_instance_mask

        keep_mask = np.isin(switch_in_instances["tmp_instance_id"].to_numpy(), np.flatnonzero(keep_instance_mask))
        switch_in_instances = cast(PointCloud, switch_in_instances[keep_mask].copy())

        if len(switch_in_instances) > 0:
            switch_in_instances["tmp_instance_id"] = make_labels_consecutive(  # type: ignore[assignment]
                switch_in_instances["tmp_instance_id"].to_numpy(dtype=np.int64)
            )

        if self._overlap_rejection_policy == "keep_replaced":
            switch_out_ids = switch_out_ids[keep_instance_mask]
            switch_in_global_indices = switch_in_global_indices[keep_instance_mask]
        else:
            switch_in_global_indices = switch_in_global_indices[keep_instance_mask]

        return (
            switch_in_instances,
            switch_out_ids,
            switch_in_global_indices,
            keep_instance_mask,
        )

    def _update_point_cloud(
        self, point_cloud: PointCloud, switch_in_instances: PointCloud, switch_out_ids: npt.NDArray
    ) -> PointCloud:
        r"""
        Updates the input point cloud by removing the replaced instances and inserting the replacement instances.

        Args:
            point_cloud: Input point cloud.
            switch_in_instances: Transformed replacement instances concatenated together.
            switch_out_ids: Local IDs of instances being replaced.

        Returns:
            Updated point cloud with instances mixed.

        Shape:
            - switch_out_ids: :math:`(I)`

            | where
            |
            | :math:`I` = number of replaced instances
        """

        point_cloud = cast(PointCloud, point_cloud[~point_cloud[self._instance_id_column].isin(switch_out_ids)])
        point_cloud["instance_is_swapped"] = np.zeros(len(point_cloud), dtype=np.uint8)

        switch_in_instances[self._instance_id_column] = switch_out_ids[switch_in_instances["tmp_instance_id"]]
        switch_in_instances.drop(columns=["tmp_instance_id"], inplace=True)
        switch_in_instances["instance_is_swapped"] = np.ones(len(switch_in_instances), dtype=np.uint8)
        point_cloud = cast(PointCloud, pd.concat([point_cloud, switch_in_instances], ignore_index=True))

        return point_cloud

    def __call__(self, point_cloud: PointCloud) -> Tuple[PointCloud, npt.NDArray, npt.NDArray]:
        """
        Applies the tree mixing transformation to the input point cloud, performing the following steps:
            1. Randomly selects input instances to replace.
            2. Finds suitable replacement instances from the global instance pool.
            3. Loads the replacement instances and transforms them to match the contexts of the replaced instances.
            4. Updates the final point cloud with the mixed instances and returns it.

        If no datasets were registered previously or the global instance pool is empty, the input point cloud is always
        returned unchanged. Otherwise, the dataset representing the full point cloud of which the input point cloud is a
        part of must have been registered beforehand via :code:`self.set_datasets`.

        Args:
            point_cloud: Point cloud to be transformed.

        Returns: Tuple with the following elements:
            - :code:`point_cloud`: Transformed point cloud.
            - :code:`switched_ids`: IDs of the instances that were replaced by new instances.
            - :code:`inserted_instance_sizes`: Size of the inserted instances including points outside the relevant
              point cloud tiles.

        Shape:
            - switched_ids: :math:`(I)`
            - inserted_instance_sizes: :math:`(I)`

            | where
            |
            | :math:`I` = number of replaced instances

        Raises:
            ValueError:
                | If the input point cloud does not contain the specified :code:`self._instance_id_column`.
                | If the input point cloud's identifier is :code:`None` or not found in the registered datasets.
        """

        # no datasets at all or no dataset with valid instances provided (yet), so no mixing possible
        if self._return_immediately:
            if not self._inplace:
                point_cloud = point_cloud.copy()
            point_cloud["instance_is_swapped"] = np.zeros(len(point_cloud), dtype=np.uint8)
            return point_cloud, np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        if self._instance_id_column not in point_cloud.columns:
            raise ValueError("Point cloud needs to contain column for instance IDs.")

        if point_cloud.identifier is None or point_cloud.identifier not in self._dataset_ids:
            raise ValueError(
                f"Point cloud is not part of a previously provided and eligible dataset, ID: {point_cloud.identifier}."
            )
        dataset_idx = self._dataset_ids.index(point_cloud.identifier)

        if not self._inplace:
            point_cloud = point_cloud.copy()

        point_cloud["instance_is_swapped"] = np.zeros(len(point_cloud), dtype=np.uint8)

        switch_out_indices = self._sample_switch_out_indices(point_cloud)

        # quit early, if no valid instance present in the first place, or if no instance was drawn to be replaced
        if len(switch_out_indices) == 0:
            return point_cloud, np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        switch_out_global_indices = self._dataset_start_indices[dataset_idx] + switch_out_indices

        switch_in_global_indices = self._sample_switch_in_global_indices(switch_out_global_indices)

        switch_in_instances = self._load_switch_in_instances(switch_in_global_indices, dataset_idx)

        switch_in_instances = self._transform_switch_in_instances(
            switch_in_instances, switch_in_global_indices, switch_out_global_indices
        )

        switch_out_ids = switch_out_indices + self._start_instance_id

        if self._reduce_overlaps_with_elastic_distortion:
            point_cloud_without_switch_out = cast(
                PointCloud, point_cloud[~point_cloud[self._instance_id_column].isin(switch_out_ids)]
            )
            switch_in_instances = self._reduce_switch_in_overlaps(point_cloud_without_switch_out, switch_in_instances)

        switch_in_instances = self._downsample_switch_in_instances(switch_in_instances)

        point_cloud_without_switch_out = cast(
            PointCloud, point_cloud[~point_cloud[self._instance_id_column].isin(switch_out_ids)]
        )

        (
            switch_in_instances,
            switch_out_ids,
            switch_in_global_indices,
            kept_replacement_mask,
        ) = self._filter_switch_in_instances_by_overlap(
            point_cloud_without_switch_out, switch_in_instances, switch_out_ids, switch_in_global_indices
        )

        if len(switch_out_ids) == 0:
            return point_cloud, np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        if self._inserted_tree_voxel_size is not None:
            inserted_instance_sizes = np.bincount(
                switch_in_instances["tmp_instance_id"].to_numpy(dtype=np.int64), minlength=len(switch_in_global_indices)
            ).astype(np.int64)
        else:
            inserted_instance_sizes = self._instance_sizes[switch_in_global_indices]

        point_cloud = self._update_point_cloud(point_cloud, switch_in_instances, switch_out_ids)

        if self._overlap_rejection_policy == "leave_empty":
            full_inserted_instance_sizes = np.zeros(len(kept_replacement_mask), dtype=np.int64)
            full_inserted_instance_sizes[kept_replacement_mask] = inserted_instance_sizes
            inserted_instance_sizes = full_inserted_instance_sizes

        return point_cloud, switch_out_ids, inserted_instance_sizes
