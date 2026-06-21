"""Abstract base class for implementing point cloud data modules."""  # pylint: disable=too-many-lines

__all__ = ["PointCloudDataModule"]

import abc
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, cast, Dict, List, Literal, Optional, Tuple, Union
from multiprocessing import Pool

from tqdm import tqdm
from jakteristics import compute_features
import numpy as np
import numpy.typing as npt
import pandas as pd
from tabulate import tabulate

from pointtorch.core import PointCloud, read
from pointtorch.operations.numpy import voxel_downsampling, make_labels_consecutive

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class PointCloudDataModule(abc.ABC):  # pylint: disable=too-many-instance-attributes
    """
    Abstract base class for implementing point cloud data modules. A point cloud data module represents a collection of
    point cloud files that can be used in model training, evaluation, or inference.

    The unprocessed point cloud files of the data module are stored in :code:`unprocessed_dir`. The data module
    implements the following data preprocessing steps:

    1. If :code:`instance_segmentation_target_column` or :code:`semantic_segmentation_target_column` are not
        :code:`None`, the point cloud columns containing the ground truth labels for instance segmentation or semantic
        segmentation are renamed accordingly if such labels are included in the dataset.
    2. If :code:`columns` is not :code:`None`, point cloud columns not listed in :code:`columns` are discarded.
    3. If :code:`remap_classes` is not :code:`None`, class IDs are renamed or aggregated as defined by
       :code:`remap_classes`.
    5. If :code:`classes_to_drop` is not :code:`None`, all points with class labels listed in :code:`classes_to_drop`
       are discarded.
    4. If the dataset contains ground truth instance IDs, the instance IDs of points not belonging to any instance are
       set to :code:`invalid_instance_id` and the valid instance IDs are mapped to a consecutive range.
    6. If :code:`features_to_add` is not :code:`None`, the features named in :code:`add_features` are computed and added
        to the point cloud.
    7. If :code:`columns_to_normalize` is not :code:`None`, the point cloud columns listed in
       :code:`columns_to_normalize` are normalized to the range :math:`[0, 1]` based on their based on their minimum
       and maximum values across all point cloud files.
    8. If :code:`downsampling_voxel_size` is not :code:`None`, the point clouds are downsampled using a voxel-based
       approach that keeps one point per voxel cell.

    The preprocessed point cloud files are stored in :code:`preprocessed_dir`.

    Args:
        unprocessed_dir: Path of the directory in which to store the unprocessed point cloud files managed by this data
            module.
        preprocessed_dir: Path of the directory in which to store the preprocessed point cloud files created by this
            data module.
        classes_to_drop: Names of classes for which the points should be removed during preprocessing. Defaults to
            :code:`None`.
        class_order: List that defines the ordering of the semantic classes have after remapping. Defaults to
            :code:`None`.
        semantic_segmentation_target_column: Name to be given to the point cloud column containing the class IDs for
            semantic segmentation, if the dataset contains such labels. Defaults to `"classification"`.
        columns: Names of the point cloud columns to be kept during preprocessing. If set to :code:`None`, all point
            cloud columns are kept. Point coordinates are always kept. Defaults to :code:`None`.
        columns_to_normalize: Names of the point cloud columns to be normalized to the range :math:`[0, 1]` during
            preprocessing.
        downsampling_voxel_size: Voxel size to be used for voxel-based downsampling. Defaults to :code:`None`, which
            means that the point clouds are not downsampled.
        voxel_downsampling_point_aggregation: Point aggregation mode used during voxel downsampling:
            :code:`"nearest_neighbor"` | :code:`"random"`.
        features_to_add: Names of geometric point features to be computed during preprocessing.
        instance_segmentation_target_column: Name to be given to the point cloud column containing the instance IDs for
            instance segmentation, if the dataset contains such labels. Defaults to `"instance_id"`.
        invalid_instance_id: ID to be assigned to points not belonging to any instance. Defaults to `-1`.
        unlabeled_instance_id: ID to be assigned to points without instance labels. Defaults to `-2`.
        unlabeled_class_id: ID to be assigned to points without semantic labels. Defaults to `-1`.
        num_processes: Number of worker processes to be used for data preparation steps that can be parallelized over
            multiple processes. Defaults to 4.
        overwrite_cache: Whether previously preprocessed and cached files should be ignored and overwritten. Defaults to
            :code:`False`.
        remap_classes: A dictionary defining which classes should be renamed or aggregated during preprocessing. The
            keys of the dictionary are the names of the renamed or aggregated class and the values are lists of original
            class names.

    Raises:
        ValueError: If :code:`unlabeled_instance_id` is the same as :code:`invalid_instance_id`.
        ValueError: If :code:`invalid_instance_id` is positive.
        ValueError: If :code:`unlabeled_instance_id` is not negative.
        ValueError: If :code:`unlabeled_class_id` is not negative.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals
        self,
        unprocessed_dir: Union[str, Path],
        preprocessed_dir: Union[str, Path],
        *,
        classes_to_drop: Optional[List[str]] = None,
        class_order: Optional[List[str]] = None,
        semantic_segmentation_target_column: str = "classification",
        columns: Optional[List[str]] = None,
        columns_to_normalize: Optional[List[str]] = None,
        downsampling_voxel_size: Optional[float] = None,
        voxel_downsampling_point_aggregation: Literal["nearest_neighbor", "random"] = "nearest_neighbor",
        features_to_add: Optional[List[Literal["verticality"]]] = None,
        instance_segmentation_target_column: str = "instance_id",
        invalid_instance_id: int = -1,
        unlabeled_instance_id: int = -2,
        unlabeled_class_id: int = -1,
        num_processes: int = 4,
        overwrite_cache: bool = False,
        remap_classes: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self._unprocessed_dir = Path(unprocessed_dir) if isinstance(unprocessed_dir, str) else unprocessed_dir
        self._preprocessed_dir = Path(preprocessed_dir) if isinstance(preprocessed_dir, str) else preprocessed_dir
        self._semantic_segmentation_target_column = semantic_segmentation_target_column
        self._instance_segmentation_target_column = instance_segmentation_target_column
        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        self._unlabeled_class_id = unlabeled_class_id
        self._num_processes = num_processes
        self._classes_to_drop = classes_to_drop
        self._downsampling_voxel_size = downsampling_voxel_size
        self._voxel_downsampling_point_aggregation = voxel_downsampling_point_aggregation
        self._remap_classes = remap_classes
        self._class_order = class_order
        self._columns = columns
        self._columns_to_normalize = columns_to_normalize
        self._features_to_add = features_to_add
        self._overwrite_cache = overwrite_cache

        if unlabeled_instance_id == invalid_instance_id:
            raise ValueError("Unlabeled instance ID must be different from invalid instance ID.")

        if invalid_instance_id > 0:
            raise ValueError("Invalid instance ID must be either a negative number or zero.")

        if unlabeled_instance_id >= 0:
            raise ValueError("Unlabeled instance ID must be a negative number.")

        if unlabeled_class_id >= 0:
            raise ValueError("Unlabeled class ID must be a negative number.")

        self._preprocessing_settings: Dict[str, Any] = {}

        self._unprocessed_dir.mkdir(exist_ok=True, parents=True)
        self._preprocessed_dir.mkdir(exist_ok=True, parents=True)

        self._class_map, self._class_id_mapping, self._classes_with_instance_labels = self._remapped_class_map()

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """

        return {}

    def is_downloaded(self) -> bool:
        """Checks whether all files of the dataset are already downloaded and cached."""

        is_downloaded = True
        for file_name, required_size in self._file_sizes().items():
            file_path = self._unprocessed_dir / file_name
            if not file_path.exists():
                is_downloaded = False
                break

            actual_size = os.path.getsize(file_path)

            if actual_size != required_size:
                is_downloaded = False
                break

        return is_downloaded

    @abc.abstractmethod
    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

    def _unprocessed_class_to_id(self) -> Dict[str, int]:
        """
        Returns:
            Mapping of class names to numeric class IDs for the unprocessed files.
        """
        return {class_name: class_id for class_id, class_name in self._unprocessed_class_map().items()}

    def class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the preprocessed files.
        """
        return self._class_map.copy()

    @abc.abstractmethod
    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available in the unprocessed
            files. They keys of the dictionary are the class names, which either can be the name of an existing semantic
            classes of the dataset or a newly introduced name for a class that results from the aggregation of several
            semantic classes. The values of the dictionary are lists of semantic class names that form the aggregated
            classes.
        """

    def classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available in the preprocessed
            files. They keys of the dictionary are the class names, which either can be the name of an existing semantic
            classes of the dataset or a newly introduced name for a class that results from the aggregation of several
            semantic classes. The values of the dictionary are lists of semantic class names that form the aggregated
            classes.
        """
        return self._classes_with_instance_labels.copy()

    @abc.abstractmethod
    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

    @abc.abstractmethod
    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

    @abc.abstractmethod
    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing. These point clouds do not
            necessarily have to contain ground truth labels.
        """

    def _unprocessed_file_paths(self) -> List[Path]:
        """
        Returns:
            File path of all unprocessed point cloud files.
        """

        file_paths = []
        file_paths.extend(self._unprocessed_train_file_paths())
        file_paths.extend(self._unprocessed_val_file_paths())
        file_paths.extend(self._unprocessed_test_file_paths())

        return file_paths

    def file_ids(self, subset: Optional[Literal["train", "val", "test"]] = None) -> List[str]:
        """
        Args:
            subset: Subset for which to return the file IDs. If set to :code:`None`, the file IDs of all point cloud
            files included in the data module are returned. Defaults to :code:`None`.

        Returns:
            File IDs of the point cloud files included in the data module in the same order as the paths returned by
            :code:`file_paths()`.
        """

        file_paths = []

        if subset is None or subset == "train":
            file_paths.extend(self._unprocessed_train_file_paths())
        if subset is None or subset == "val":
            file_paths.extend(self._unprocessed_val_file_paths())
        if subset is None or subset == "test":
            file_paths.extend(self._unprocessed_test_file_paths())

        file_ids = [file_path.relative_to(self._unprocessed_dir).with_suffix("").as_posix() for file_path in file_paths]

        return file_ids

    def file_paths(
        self, subset: Optional[Literal["train", "val", "test"]] = None, downsampled: bool = True
    ) -> List[Path]:
        """

        Args:
            subset: Subset for which to return the point cloud file paths. If set to :code:`None`, the paths of all
                preprocessed point cloud files included in the data module are returned. Defaults to :code:`None`.
            downsampled: Whether the path of the downsampled or the full resolution point cloud files is to be returned.
                Defaults to `True`.

        Returns:
            File paths of the preprocessed point cloud files in the same order as the paths returned by
            :code:`file_ids()`.
        """

        unprocessed_file_paths = []

        if subset is None or subset == "train":
            unprocessed_file_paths.extend(self._unprocessed_train_file_paths())
        if subset is None or subset == "val":
            unprocessed_file_paths.extend(self._unprocessed_val_file_paths())
        if subset is None or subset == "test":
            unprocessed_file_paths.extend(self._unprocessed_test_file_paths())

        file_paths = []
        for file_path in unprocessed_file_paths:
            settings_hash = self._hash_preprocess_settings()
            resolution_specifier = "downsampled" if downsampled else "full_resolution"
            file_paths.append(
                Path(self._preprocessed_dir)
                / settings_hash
                / resolution_specifier
                / Path(file_path).relative_to(self._unprocessed_dir).with_suffix(".h5")
            )

        return file_paths

    def class_to_id(self, class_name: str) -> int:
        """
        Args:
            class_name: Name of a class in the dataset.

        Returns:
            Class ID of the given class.

        Raises:
            KeyError: If the given name is not a valid class name.
        """
        inverse_class_map = dict((v, k) for k, v in self.class_map().items())

        if class_name not in inverse_class_map:
            raise KeyError(f"{class_name} is not a valid class name.")

        return inverse_class_map[class_name]

    def id_to_class(self, class_id: int) -> str:
        """
        Args:
            class_id: ID of a class in the dataset.

        Returns:
            Name of the given class.

        Raises:
            KeyError: If the given ID is not a valid class ID.
        """

        if class_id not in self.class_map():
            raise KeyError(f"{class_id} is not a valid class ID.")

        return self.class_map()[class_id]

    @abc.abstractmethod
    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

    def semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels, or :code:`None` if no such
            labels are available.
        """
        if self._unprocessed_semantic_segmentation_target_column() is not None:
            return self._semantic_segmentation_target_column

        return None

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does
            not contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """
        return None

    def unlabeled_class_id(self) -> Optional[int]:
        """
        ID assigned to points without semantic labels. If the dataset does not contain unlabeled points for instance
            segmentation, :code:`None` is returned.
        """
        if self._unprocessed_unlabeled_class_ids() is not None:
            return self._unlabeled_class_id

        return None

    @abc.abstractmethod
    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

    def instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels, or :code:`None` if no such
            labels are available.
        """
        if self._unprocessed_instance_segmentation_target_column() is not None:
            return self._instance_segmentation_target_column

        return None

    @abc.abstractmethod
    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset does
        not contain labels for instance segmentation, :code:`None` should be returned.
        """

    def invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance. If the dataset does not contain labels for instance
            segmentation, :code:`None` is returned.
        """
        if self._unprocessed_invalid_instance_id() is not None:
            return self._invalid_instance_id

        return None

    def _unprocessed_unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does
            not contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """
        return None

    def unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels. If the dataset does not contain unlabeled points for instance
        segmentation, :code:`None` is returned.
        """
        if self._unprocessed_unlabeled_instance_id() is not None:
            return self._unlabeled_instance_id

        return None

    def _remapped_class_map(  # pylint: disable=too-many-branches,too-many-locals,too-many-statements
        self,
    ) -> Tuple[Dict[int, str], npt.NDArray, Dict[str, List[str]]]:
        """
        Remaps class IDs of a point cloud based on :code:`self._remap_classes`.

        Returns:
            Updated class map, a mapping of original class IDs to updated class IDs, and a mapping defining the classes
            for which instance labels are available.
        """

        remapped_class_map = {}
        remap_classes_inverse = {}
        unprocessed_unlabeled_class_ids = (  # pylint: disable=assignment-from-none
            self._unprocessed_unlabeled_class_ids()
        )
        unprocessed_unlabeled_class_names = (
            {self._unprocessed_class_map()[class_id] for class_id in unprocessed_unlabeled_class_ids}
            if unprocessed_unlabeled_class_ids is not None
            else set()
        )
        max_class_id = (
            np.array(list(self._unprocessed_class_map().keys())).max()
            if len(self._unprocessed_class_map().keys()) > 0
            else 0
        )
        class_id_remapping = np.full(
            max_class_id + 1,
            dtype=np.int64,
            fill_value=-1,
        )
        remapped_classes_with_instance_labels = {}
        if self._remap_classes is not None:
            for aggregated_class_name, classes_to_aggregate in self._remap_classes.items():
                for class_name in classes_to_aggregate:
                    remap_classes_inverse[class_name] = aggregated_class_name

        new_class_id = 0
        new_aggregated_class_ids = {}
        for old_class_id, class_name in sorted(self._unprocessed_class_map().items()):
            if unprocessed_unlabeled_class_ids is not None and old_class_id in unprocessed_unlabeled_class_ids:
                continue
            if self._classes_to_drop is not None and class_name in self._classes_to_drop:
                continue
            if (self._remap_classes is None) or (not class_name in remap_classes_inverse):
                remapped_class_map[new_class_id] = class_name
                class_id_remapping[old_class_id] = new_class_id
                new_class_id += 1
            else:
                if self._remap_classes is not None:
                    aggregated_class_name = remap_classes_inverse[class_name]
                    if not aggregated_class_name in new_aggregated_class_ids:
                        new_aggregated_class_ids[aggregated_class_name] = new_class_id
                        remapped_class_map[new_class_id] = aggregated_class_name
                        class_id_remapping[old_class_id] = new_class_id
                        new_class_id += 1
                    else:
                        remapped_class_map[new_aggregated_class_ids[aggregated_class_name]] = aggregated_class_name
                        class_id_remapping[old_class_id] = new_aggregated_class_ids[aggregated_class_name]

        class_to_id_remapped = {class_name: class_id for class_id, class_name in remapped_class_map.items()}
        if self._class_order is not None:
            reordered_class_map = {}
            reordered_class_id_remapping = np.full(
                max_class_id + 1,
                dtype=np.int64,
                fill_value=-1,
            )

            class_id = 0
            for class_name in self._class_order:
                if class_name in unprocessed_unlabeled_class_names:
                    continue
                reordered_class_map[class_id] = class_name
                class_mask = class_id_remapping == class_to_id_remapped[class_name]
                reordered_class_id_remapping[class_mask] = class_id
                class_id += 1
        else:
            reordered_class_map = remapped_class_map
            reordered_class_id_remapping = class_id_remapping

        for class_name, subclass_names in self._unprocessed_classes_with_instance_labels().items():
            if class_name in unprocessed_unlabeled_class_names:
                continue
            if self._classes_to_drop is not None and class_name in self._classes_to_drop:
                continue
            remapped_class_name = remap_classes_inverse.get(class_name, class_name)
            remapped_subclass_names = []
            for subclass_name in subclass_names:
                if subclass_name in unprocessed_unlabeled_class_names:
                    continue
                if self._classes_to_drop is not None and subclass_name in self._classes_to_drop:
                    continue

                remapped_subclass_name = remap_classes_inverse.get(subclass_name, subclass_name)
                if remapped_subclass_name not in remapped_subclass_names:
                    remapped_subclass_names.append(remapped_subclass_name)
            if len(remapped_subclass_names) > 0:
                remapped_classes_with_instance_labels[remapped_class_name] = remapped_subclass_names

        return reordered_class_map, reordered_class_id_remapping, remapped_classes_with_instance_labels

    def _custom_preprocessing(
        self, point_cloud: PointCloud, file_id: str  # pylint: disable=unused-argument
    ) -> PointCloud:
        """
        Method that can be overwritten to implement custom preprocessing to the point cloud. If the behaviour of this
        method depends on instance attributes, these instance attributes must be stored in
        :code:`self._processing_settings` in the constructor to ensure that the cache is invalidated when preprocessing
        settings change.

        Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID of the point cloud to preprocess.

        Returns:
            The point cloud (unchanged unless overridden).
        """
        return point_cloud

    def _rename_columns(self, point_cloud: PointCloud) -> PointCloud:
        """
        Renames the semantic segmentation and instance segmentation target columns of the point cloud.

        Args:
            point_cloud: Point cloud whose columns are to be renamed.

        Returns:
            The point cloud with renamed columns.
        """

        if self._unprocessed_semantic_segmentation_target_column() is not None:
            if (
                self._unprocessed_semantic_segmentation_target_column() != self._semantic_segmentation_target_column
                and self._semantic_segmentation_target_column in point_cloud.columns
            ):
                logger.warning("Overwriting %s column.", self._semantic_segmentation_target_column)
                point_cloud.drop([self._semantic_segmentation_target_column], axis=1, inplace=True)
            point_cloud = point_cloud.rename(
                {self._unprocessed_semantic_segmentation_target_column(): self._semantic_segmentation_target_column},
                axis=1,
            )
        if self._unprocessed_instance_segmentation_target_column() is not None:
            if (
                self._unprocessed_instance_segmentation_target_column() != self._instance_segmentation_target_column
                and self._instance_segmentation_target_column in point_cloud.columns
            ):
                logger.warning("Overwriting %s column.", self._instance_segmentation_target_column)
                point_cloud.drop([self._instance_segmentation_target_column], axis=1, inplace=True)

            point_cloud = point_cloud.rename(
                {self._unprocessed_instance_segmentation_target_column(): self._instance_segmentation_target_column},
                axis=1,
            )

        return point_cloud

    def _filter_columns(self, point_cloud: PointCloud) -> PointCloud:
        """
        Filter the columns of a point cloud. If :code:`self._columns` is not :code:`None`, only the coordinate columns
        and the columns listed in :code:`self._columns` are kept.

        Args:
            point_cloud: Point cloud whose columns are to be filtered.

        Returns:
            The point cloud with remapped class IDs.
        """

        if self._columns is None:
            return point_cloud

        columns_to_keep = self._columns.copy()
        for coord_column in reversed(["x", "y", "z"]):
            if coord_column not in columns_to_keep:
                columns_to_keep = [coord_column, *columns_to_keep]
        semantic_segmentation_target_column = self.semantic_segmentation_target_column()
        if semantic_segmentation_target_column not in columns_to_keep:
            if semantic_segmentation_target_column is not None:
                columns_to_keep.append(semantic_segmentation_target_column)
        instance_segmentation_target_column = self.instance_segmentation_target_column()
        if instance_segmentation_target_column not in columns_to_keep:
            if instance_segmentation_target_column is not None:
                columns_to_keep.append(instance_segmentation_target_column)

        point_cloud = point_cloud[columns_to_keep]

        return point_cloud

    def _remap_class_ids(self, point_cloud: PointCloud) -> PointCloud:
        """
        Remaps class IDs of a point cloud.

        Args:
            point_cloud: Point cloud whose class IDs are to be remapped.

        Returns:
            The point cloud with remapped class IDs.

        Raises:
            KeyError: If the point cloud contains class IDs not defined in the dataset.
        """
        if self._semantic_segmentation_target_column not in point_cloud.columns:
            return point_cloud

        unprocessed_unlabeled_class_ids = (  # pylint: disable=assignment-from-none
            self._unprocessed_unlabeled_class_ids()
        )

        if self._semantic_segmentation_target_column in point_cloud.columns:

            original_class_ids = point_cloud[self._semantic_segmentation_target_column].to_numpy()
            unique_original_class_ids = np.unique(original_class_ids, sorted=False)

            if unprocessed_unlabeled_class_ids is not None:
                unique_original_class_ids = unique_original_class_ids[
                    ~np.isin(unique_original_class_ids, unprocessed_unlabeled_class_ids)
                ]

            expected_original_class_ids = np.argwhere(self._class_id_mapping >= 0).flatten()

            unknown_class_ids = np.setdiff1d(unique_original_class_ids, expected_original_class_ids)
            if len(unknown_class_ids) > 0:
                raise KeyError(f"Point cloud contains undefined class IDs: {unknown_class_ids}")

        if (
            unprocessed_unlabeled_class_ids is None
            and self._remap_classes is None
            and self._classes_to_drop is None
            and (self._class_id_mapping == np.arange(len(self._class_id_mapping))).all()
            and self._class_order is None
        ):
            return point_cloud

        if self._semantic_segmentation_target_column in point_cloud.columns:
            if unprocessed_unlabeled_class_ids is not None:
                labeled_indices = np.flatnonzero(~np.isin(original_class_ids, unprocessed_unlabeled_class_ids))
                remapped_class_ids = np.full_like(
                    original_class_ids, fill_value=self._unlabeled_class_id, dtype=np.int64
                )
                remapped_class_ids[labeled_indices] = self._class_id_mapping[original_class_ids[labeled_indices]]
            else:
                remapped_class_ids = self._class_id_mapping[original_class_ids]

            point_cloud[self._semantic_segmentation_target_column] = remapped_class_ids

        return point_cloud

    def _drop_classes(self, point_cloud: PointCloud) -> PointCloud:
        """
        Drops points whose class ID is listed in :code:`self._drop_classes`.

        Args:
            point_cloud: Point cloud to be filtered.

        Returns:
            The filtered point cloud.

        Raises:
            ValueError: If the point cloud is empty after filtering.
        """

        if self._classes_to_drop is None:
            return point_cloud

        class_to_id_unprocessed = {
            class_name: class_id for (class_id, class_name) in self._unprocessed_class_map().items()
        }

        if self._classes_to_drop is not None:
            class_ids_to_drop = [class_to_id_unprocessed[class_name] for class_name in self._classes_to_drop]
            point_cloud = point_cloud.loc[
                ~point_cloud[self._semantic_segmentation_target_column].isin(class_ids_to_drop)
            ]

        if len(point_cloud) == 0:
            raise ValueError(f"The point cloud is empty after dropping classes {self._classes_to_drop}.")

        return point_cloud

    def _remap_instance_ids(self, point_cloud: PointCloud) -> PointCloud:
        """
        Sets the instance IDs of points not belonging to any instance to :code:`self._invalid_instance_id` and maps the
        valid instance IDs to a consecutive range. If the dataset does not contain ground truth instance IDs, the point
        cloud is not modified.

        Args:
            point_cloud: Point cloud for which the instance IDs are to be remapped.

        Returns:
            Point cloud with remapped instance IDs.
        """

        if self._instance_segmentation_target_column not in point_cloud.columns:
            return point_cloud

        point_cloud[self._instance_segmentation_target_column] = point_cloud[
            self._instance_segmentation_target_column
        ].astype(np.int64)

        unlabeled_instance_mask = None

        if self._unprocessed_unlabeled_instance_id() is not None:
            unlabeled_instance_mask = (
                point_cloud[self._instance_segmentation_target_column] == self._unprocessed_unlabeled_instance_id()
            ).to_numpy()
            point_cloud.loc[unlabeled_instance_mask, self._instance_segmentation_target_column] = (
                self._unlabeled_instance_id
            )

        invalid_instance_mask = (
            point_cloud[self._instance_segmentation_target_column] == self._unprocessed_invalid_instance_id()
        ).to_numpy()

        if self.semantic_segmentation_target_column() is not None:
            classes_without_instance_ids_mask = np.ones(len(point_cloud), dtype=bool)
            for subclass_names in self.classes_with_instance_labels().values():
                for subclass_name in subclass_names:
                    class_id = self.class_to_id(subclass_name)
                    semantic_segmentation_mask = point_cloud[self.semantic_segmentation_target_column()] == class_id
                    classes_without_instance_ids_mask[semantic_segmentation_mask] = False

            invalid_instance_mask = np.logical_or(invalid_instance_mask, classes_without_instance_ids_mask)

        if unlabeled_instance_mask is not None:
            invalid_instance_mask = np.logical_and(invalid_instance_mask, ~unlabeled_instance_mask)

        point_cloud.loc[invalid_instance_mask, self._instance_segmentation_target_column] = self._invalid_instance_id
        valid_instance_mask = np.logical_not(invalid_instance_mask)

        if unlabeled_instance_mask is not None:
            valid_instance_mask = np.logical_and(valid_instance_mask, ~unlabeled_instance_mask)

        point_cloud.loc[valid_instance_mask, self._instance_segmentation_target_column] = cast(
            np.ndarray,
            make_labels_consecutive(
                point_cloud.loc[valid_instance_mask, self._instance_segmentation_target_column].to_numpy(),
                start_id=max(0, self._invalid_instance_id + 1),
                inplace=True,
            ),
        )

        return point_cloud

    @staticmethod
    def replace_nan(features: npt.NDArray) -> npt.NDArray:
        """
        Replaces NaN values in an array by the columnwise mean value of the finite values.

        Args:
            features: Array in which to replace the NaN values.

        Returns:
            Array with NaN values replaced by the mean of the finite values.
        """

        nan_mask = np.isnan(features)
        mean_values = np.nanmean(features, axis=0)
        logger.info("Replacing %d NaN values with the mean feature values.", nan_mask.sum())

        for column_idx in range(features.shape[1]):
            if nan_mask[:, column_idx].sum() > 0:
                features[:, column_idx][nan_mask[:, column_idx]] = mean_values[column_idx]

        return features

    def _add_features(self, point_cloud: PointCloud, radius: float = 0.35) -> PointCloud:
        """
        Computes geometric features of each point in a point cloud based on its radius neighborhood.

        Args:
            point_cloud: Point cloud for which to compute the features.
            radius: Radius of the neighborhoods used to compute the features.
            feature_names: Names of the features to compute.

        Returns:
            Point cloud with additional columns containing the computed features.
        """

        if self._features_to_add is None:
            return point_cloud

        features = compute_features(
            point_cloud.xyz(),
            search_radius=radius,
            num_threads=self._num_processes,
            feature_names=self._features_to_add,
        )
        features = self.replace_nan(features)
        features = features.astype(np.float32)
        point_cloud[self._features_to_add] = features

        return point_cloud

    def _get_min_max_column_values(self) -> Dict[str, Dict[str, float]]:
        """
        Computes the minimum and maximum values of all columns listed in :code:`self._columns_to_normalize` across all
        point clouds in the dataset. The values are written to a JSON file in order to cache them for later access.

        Returns:
            Dictionary containing the minimum and maximum values of each feature listed in
            :code:`self._columns_to_normalize`.

        Raises:
            KeyError: If the point_cloud does not contain some of the features listed in
            :code:`self._columns_to_normalize`.
        """

        if self._columns_to_normalize is None:
            return {}

        json_file_path = os.path.join(self._preprocessed_dir, self._hash_preprocess_settings(), "min_max_values.json")

        if os.path.exists(json_file_path) and not self._overwrite_cache:
            with open(json_file_path, "r", encoding="utf-8") as file:
                return json.load(file)

        min_max_values = {column: {"min": np.inf, "max": -np.inf} for column in self._columns_to_normalize}
        for unprocessed_file_path in self._unprocessed_file_paths():
            point_cloud = read(unprocessed_file_path)
            for column in self._columns_to_normalize:
                if column not in point_cloud:
                    raise KeyError(f"The point cloud does not contain a column named '{column}'.")
                min_value = float(point_cloud[column].min())
                max_value = float(point_cloud[column].max())

                if min_value < min_max_values[column]["min"]:
                    min_max_values[column]["min"] = min_value
                if max_value > min_max_values[column]["max"]:
                    min_max_values[column]["max"] = max_value

        os.makedirs(os.path.dirname(json_file_path), exist_ok=True)
        with open(json_file_path, "w", encoding="utf-8") as file:
            json.dump(min_max_values, file, indent=4)

        return min_max_values

    def _normalize_columns(self, point_cloud: PointCloud, min_max_values: Dict[str, Dict[str, float]]) -> PointCloud:
        """
        Normalizes those columns of a point cloud that are listed in :code:`self._columns_to_normalize` using the
        minimum and maximum values in :code:`min_max_values`.

        Args:
            point_cloud: Point cloud to be normalized.
            min_max_values: Dictionary containing the minimum and maximum values of each feature to normalize.

        Returns:
            The normalized point cloud.

        Raises:
            KeyError: If the :code:`min_max_values` or :code:`point_cloud` does not contain some of the features listed
            in :code:`self._columns_to_normalize`.
        """

        if self._columns_to_normalize is None:
            return point_cloud

        for column in self._columns_to_normalize:
            if column not in min_max_values:
                raise KeyError(f"The min_max_values dictionary does not contain a column named '{column}'.")
            if column not in point_cloud:
                raise KeyError(f"The point cloud does not contain a column named '{column}'.")

            min_value = min_max_values[column]["min"]
            max_value = min_max_values[column]["max"]
            point_cloud[column] = point_cloud[column].astype(np.float64)
            point_cloud[column] = (point_cloud[column].to_numpy() - min_value) / (max_value - min_value)

        return point_cloud

    def _downsample(self, point_cloud: PointCloud) -> Tuple[PointCloud, npt.NDArray, npt.NDArray]:
        """
        Downsamples a point cloud using the voxel size defined by :code:`self._downsampling_voxel_size`.

        Args:
            point_cloud: Point cloud to be downsampled.

        Returns: A tuple with the following elements:
            - :code:`downsampled_point_cloud`: The downsampled point cloud.
            - :code:`downsampling_indices` The indices of the points kept during downsampling with respect to the
              original point cloud.
            - :code:`voxel_indices`. Index of the voxel in which each point from the original point cloud is located.
        """

        if self._downsampling_voxel_size is None:
            return point_cloud, np.arange(len(point_cloud), dtype=np.int64), np.arange(len(point_cloud), dtype=np.int64)

        _, indices, voxel_indices = voxel_downsampling(
            point_cloud.xyz(),
            self._downsampling_voxel_size,
            point_aggregation=self._voxel_downsampling_point_aggregation,
            preserve_order=True,
        )
        return point_cloud.iloc[indices], indices, voxel_indices

    def _prepare_dataset(self) -> None:
        """
        Method that can be overwritten to implement dataset-specific preprocessing steps. This method is called before
        :code:`self._preprocess_dataset`.
        """

    def _preprocess_dataset(self):  # pylint: disable=too-many-branches, too-many-locals
        """
        Method that preprocesses all point cloud files in the dataset. Can be parallelized with
        :code:`self._num_processes`.
        """

        min_max_values = self._get_min_max_column_values()

        settings_hash = self._hash_preprocess_settings()

        if self._num_processes > 1:
            pool_args = [(x, settings_hash, min_max_values) for x in self._unprocessed_file_paths()]

            with Pool(processes=self._num_processes) as pool:
                progress_bar = tqdm(total=len(pool_args))

                def update_progress_bar(file_path):
                    progress_bar.set_description(
                        f"Preprocessed {self.__class__.__name__.removesuffix('DataModule')} dataset ({file_path})."
                    )
                    progress_bar.update()

                results = []

                for args in pool_args:
                    results.append(
                        pool.apply_async(self._preprocess_single_point_cloud, args=args, callback=update_progress_bar)
                    )

                pool.close()
                pool.join()

                for r in results:
                    r.get()

        else:
            progress_bar = tqdm(self._unprocessed_file_paths())
            for unprocessed_file_path in progress_bar:
                relative_path = unprocessed_file_path.relative_to(self._unprocessed_dir)

                description = (
                    f"Preprocess {self.__class__.__name__.removesuffix('DataModule')} dataset ({relative_path})."
                )
                progress_bar.set_description(description)

                self._preprocess_single_point_cloud(unprocessed_file_path, settings_hash, min_max_values)

    def _preprocess_single_point_cloud(
        self, unprocessed_file_path: Path, settings_hash: str, min_max_values: Dict[str, Dict[str, float]]
    ) -> Path:
        """
        Method that preprocesses a single point cloud file.

        Args:
            unprocessed_file_path: File path of the unprocessed point cloud file.
            settings_hash: Hash of the preprocessing settings.
            min_max_values: Dictionary containing the minimum and maximum values of each feature to normalize
                across all point clouds in the dataset.

        Returns:
            Relative path of the preprocessed point cloud file with respect to :code:`self._unprocessed_dir`.
        """

        relative_path = unprocessed_file_path.relative_to(self._unprocessed_dir)

        file_path_downsampled = (self._preprocessed_dir / settings_hash / "downsampled" / relative_path).with_suffix(
            ".h5"
        )
        file_path_full = (self._preprocessed_dir / settings_hash / "full_resolution" / relative_path).with_suffix(".h5")

        if file_path_full.exists() and file_path_downsampled.exists() and not self._overwrite_cache:
            return relative_path
        point_cloud = read(unprocessed_file_path)
        point_cloud.identifier = relative_path.with_suffix("").as_posix()

        point_cloud = self._custom_preprocessing(
            point_cloud, str(unprocessed_file_path.relative_to(self._unprocessed_dir)).replace("\\", "/")
        )
        point_cloud = self._rename_columns(point_cloud)
        point_cloud = self._filter_columns(point_cloud)
        point_cloud = self._drop_classes(point_cloud)

        point_cloud = self._remap_class_ids(point_cloud)
        point_cloud = self._remap_instance_ids(point_cloud)
        point_cloud = self._add_features(point_cloud)
        point_cloud = self._normalize_columns(point_cloud, min_max_values)

        downsampled_point_cloud, indices, inverse_indices = self._downsample(point_cloud)

        is_in_downsampled = np.zeros(len(point_cloud), dtype=bool)
        is_in_downsampled[indices] = True

        point_cloud["is_in_downsampled"] = is_in_downsampled
        downsampled_index = np.full(len(point_cloud), fill_value=-1, dtype=np.int64)
        downsampled_index[indices] = np.arange(len(indices), dtype=np.int64)
        point_cloud["downsampled_index"] = downsampled_index

        file_path_full.parent.mkdir(parents=True, exist_ok=True)
        point_cloud.to(file_path_full)

        downsampled_point_cloud["full_resolution_index"] = indices
        downsampled_point_cloud["downsampled_index"] = np.arange(len(downsampled_point_cloud), dtype=np.int64)

        file_path_downsampled.parent.mkdir(parents=True, exist_ok=True)
        downsampled_point_cloud.to(file_path_downsampled)

        return relative_path

    def preprocess(self):
        """
        Preprocesses the dataset.
        """

        self._prepare_dataset()
        self._preprocess_dataset()
        self._compute_summary_statistics()

    def _hash_preprocess_settings(self) -> str:
        """
        Computes a hash of the preprocessing settings can be used as an identifier for caching.

        Returns:
            Hash of the preprocessing settings.
        """

        data_module_properties = [
            str(self._classes_to_drop),
            str(self._columns),
            str(self._columns_to_normalize),
            str(self._downsampling_voxel_size),
            str(self._voxel_downsampling_point_aggregation),
            str(self._features_to_add),
            str(self._remap_classes),
            str(self._class_order),
        ]
        data_module_properties.extend(str(x) for x in self._preprocessing_settings.values())

        if self._unprocessed_semantic_segmentation_target_column() is not None:
            data_module_properties.append(self._semantic_segmentation_target_column)

        if self._unprocessed_instance_segmentation_target_column() is not None:
            data_module_properties.append(self._instance_segmentation_target_column)

        if self._unprocessed_invalid_instance_id() is not None:
            data_module_properties.append(str(self._invalid_instance_id))

        if self._unprocessed_unlabeled_instance_id() is not None:
            data_module_properties.append(str(self._unlabeled_instance_id))

        if self._unprocessed_unlabeled_class_ids() is not None:
            data_module_properties.append(str(self._unlabeled_class_id))

        return hashlib.md5("".join(data_module_properties).encode("utf-8")).hexdigest()[:20]

    def _compute_summary_statistics_for_file(  # pylint: disable=too-many-locals
        self, point_cloud: PointCloud, identifier: str, subset: str, preprocessed: bool
    ) -> Dict[str, Union[str, int]]:
        """
        Computes summary statistics for a point cloud.

        Args:
            point_cloud: Point cloud for which to compute the summary statistics.
            identifier: Identifier of the point cloud.
            preprocessed: Whether the point cloud is already preprocessed.

        Returns:
            Dictionary containing the following keys:
            - :code:`File`: Identifier of the point cloud.
            - :code:`Subset`: Can contain either the values "train", "val", or "test" and indicates whether a point
              cloud belongs to the training, validation, or test set.
            - :code:`Total`: Total number of points in the point cloud.
            - :code:`<class name>`: Number of points assigned to a given class.
            - :code:`Unlabeled`: Number of points assigned to :code:`unlabeled_class_id` for preprocessed point clouds.
            - :code:`Instances`: Number of distinct instances in the point cloud.
        """

        invalid_instance_id: Optional[int]
        if preprocessed:
            semantic_segmentation_target_column: Optional[str] = self._semantic_segmentation_target_column
            instance_segmentation_target_column: Optional[str] = self._instance_segmentation_target_column
            invalid_instance_id = self._invalid_instance_id
            unlabeled_instance_id = self.unlabeled_instance_id()
        else:
            semantic_segmentation_target_column = self._unprocessed_semantic_segmentation_target_column()
            instance_segmentation_target_column = self._unprocessed_instance_segmentation_target_column()
            invalid_instance_id = self._unprocessed_invalid_instance_id()
            unlabeled_instance_id = self._unprocessed_unlabeled_instance_id()  # pylint: disable=assignment-from-none

        stats: Dict[str, Union[str, int]] = {"File": identifier, "Subset": subset, "Total": len(point_cloud)}
        if semantic_segmentation_target_column in point_cloud.columns:
            class_map = self.class_map() if preprocessed else self._unprocessed_class_map()
            for class_id, class_name in class_map.items():
                stats[class_name] = int((point_cloud[semantic_segmentation_target_column] == class_id).sum())
            if preprocessed and self.unlabeled_class_id() is not None:
                stats["Unlabeled"] = int(
                    (point_cloud[semantic_segmentation_target_column] == self.unlabeled_class_id()).sum()
                )
        if instance_segmentation_target_column in point_cloud.columns:
            if semantic_segmentation_target_column in point_cloud.columns:
                for class_name, subclass_names in self.classes_with_instance_labels().items():
                    semantic_segmentation_mask = np.zeros(len(point_cloud), dtype=bool)
                    for subclass_name in subclass_names:
                        mask = point_cloud[semantic_segmentation_target_column] == self.class_to_id(subclass_name)
                        semantic_segmentation_mask = np.logical_or(semantic_segmentation_mask, mask)
                    instance_ids = point_cloud.loc[
                        semantic_segmentation_mask, instance_segmentation_target_column
                    ].unique()
                    instance_ids = instance_ids[instance_ids != invalid_instance_id]
                    if unlabeled_instance_id is not None:
                        instance_ids = instance_ids[instance_ids != unlabeled_instance_id]
                    stats[f"{class_name}Instances"] = len(instance_ids)
            else:
                instance_ids = point_cloud[instance_segmentation_target_column].unique()
                instance_ids = instance_ids[instance_ids != invalid_instance_id]
                if unlabeled_instance_id is not None:
                    instance_ids = instance_ids[instance_ids != unlabeled_instance_id]
                stats["Instances"] = len(instance_ids)

        return stats

    def _compute_summary_statistics(self) -> None:  # pylint: disable=too-many-locals
        """
        Computes summary statistics for all point clouds of the data module and stores them in a CSV file.
        """

        settings_hash = self._hash_preprocess_settings()
        stats_path_unprocessed = self._unprocessed_dir / "summary_statistics.csv"
        stats_path_preprocessed_full = (
            self._preprocessed_dir / settings_hash / "full_resolution" / "summary_statistics.csv"
        )
        stats_path_preprocessed_downsampled = (
            self._preprocessed_dir / settings_hash / "downsampled" / "summary_statistics.csv"
        )

        for stats_path, processing in [
            (stats_path_unprocessed, "unprocessed"),
            (stats_path_preprocessed_full, "preprocessed_full_resolution"),
            (stats_path_preprocessed_downsampled, "preprocessed_downsampled"),
        ]:

            if os.path.exists(stats_path) and not self._overwrite_cache:
                stats_df = pd.read_csv(stats_path)
            else:
                stats = []
                unprocessed_files: List[Tuple[str, Path]] = []
                for subset, unprocessed_file_paths in [
                    ("train", self._unprocessed_train_file_paths()),
                    ("val", self._unprocessed_val_file_paths()),
                    ("test", self._unprocessed_test_file_paths()),
                ]:
                    unprocessed_files.extend(zip([subset] * len(unprocessed_file_paths), unprocessed_file_paths))

                for subset, unprocessed_file_path in unprocessed_files:
                    relative_path = unprocessed_file_path.relative_to(self._unprocessed_dir).as_posix()
                    if processing == "unprocessed":
                        file_path = unprocessed_file_path
                    else:
                        resolution_specifier = "full_resolution" if "full_resolution" in processing else "downsampled"
                        file_path = (
                            self._preprocessed_dir / settings_hash / resolution_specifier / relative_path
                        ).with_suffix(".h5")

                    point_cloud = read(file_path)
                    stats.append(
                        self._compute_summary_statistics_for_file(
                            point_cloud, relative_path, subset, preprocessed=processing.startswith("preprocessed")
                        )
                    )

                if len(stats) > 0:
                    keys = list(stats[0].keys())
                    total_stats: Dict[str, Union[str, int]] = {"File": "Total", "Subset": ""}
                    for key in keys:
                        if key not in ["File", "Subset"]:
                            total_stats[key] = sum(cast(int, item[key]) for item in stats)
                    stats.append(total_stats)

                stats_df = pd.DataFrame(stats)
                os.makedirs(stats_path.parent, exist_ok=True)
                stats_df.to_csv(stats_path, index=False)

    def statistics(
        self,
        processing: Literal["unprocessed", "preprocessed_full_resolution", "preprocessed_downsampled"] = "unprocessed",
    ) -> pd.DataFrame:
        """
        Provides summary statistics for the data module.

        Args:
            subset: Subset for which to return the statistics. If set to :code:`None`, the statistics of the entire
                dataset are returned. Defaults to :code:`None`.
            processing: Processing variant for which to return the statistics: :code:`"unprocessed"`: unprocessed point
                clouds | :code:`"preprocessed_full_resolution"`: preprocessed point clouds before downsampling |
                :code:`"preprocessed_downsampled"`: preprocessed point clouds after downsampling.

        Returns:
            Summary statistics for the data module. The returned pd.DataFrame contains the following columns:
            - :code:`File`: Identifier of the point cloud.
            - :code:`Subset`: Can contain either the values "train", "val", or "test" and indicates whether a point
              cloud belongs to the training, validation, or test set.
            - :code:`Total`: Total number of points in the point cloud.
            - :code:`<class name>`: Number of points assigned to a given class.
            - :code:`Unlabeled`: Number of points assigned to :code:`unlabeled_class_id` for preprocessed point clouds.
            - :code:`Instances`: Number of distinct instances in the point cloud.
        """
        if processing not in ["unprocessed", "preprocessed_full_resolution", "preprocessed_downsampled"]:
            raise KeyError(f"Invalid value for 'processing': {processing}")

        if processing == "unprocessed":
            stats_path = self._unprocessed_dir / "summary_statistics.csv"
        else:
            resolution_specifier = "full_resolution" if "full_resolution" in processing else "downsampled"
            settings_hash = self._hash_preprocess_settings()
            stats_path = self._preprocessed_dir / settings_hash / resolution_specifier / "summary_statistics.csv"

        if not stats_path.exists():
            self._compute_summary_statistics()

        return pd.read_csv(stats_path)

    def __str__(self) -> str:
        """
        Returns:
            String representation of the data module.
        """

        return tabulate(
            self.statistics(), headers=list(self.statistics().columns), tablefmt="psql"  # type: ignore[arg-type]
        )

    def class_distribution(
        self,
        subset: Optional[Literal["train", "val", "test"]] = None,
        processing: Literal["unprocessed", "preprocessed_full_resolution", "preprocessed_downsampled"] = "unprocessed",
    ) -> npt.NDArray:
        r"""
        Args:
            subset: Subset for which to return the class distribution. If set to :code:`None`, the class distributon of
                the entire dataset is returned. Defaults to :code:`None`.
            processing: Processing variant for which to return the class distribution: :code:`"unprocessed"`:
                unprocessed point clouds | :code:`"preprocessed_full_resolution"`: preprocessed point clouds before
                downsampling | :code:`"preprocessed_downsampled"`: preprocessed point clouds after downsampling.

        Returns:
            Array containing the number of points for each class.

        Shape:
            - Output: :math:`(C)`

              | where
              |
              | :math:`C = \text{ number of classes}`
        """

        stats = self.statistics(processing=processing)

        if subset is not None:
            stats = stats[stats["Subset"] == subset]
            stats = stats[stats["File"] != "Total"]
        else:
            stats = stats[stats["File"] == "Total"]

        class_map = self.class_map()
        class_distribution = np.zeros(len(class_map), dtype=np.int64)

        for class_id, class_name in class_map.items():
            class_distribution[class_id] = stats[class_name].sum()

        return class_distribution
