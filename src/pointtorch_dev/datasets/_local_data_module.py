"""Data module for creating custom local dasets."""

__all__ = ["LocalDataModule"]

from pathlib import Path
from typing import Optional, Literal, Dict, List, Union

from pointtorch.io import PointCloudReader
from ._point_cloud_data_module import PointCloudDataModule


class LocalDataModule(PointCloudDataModule):
    """
    This class loads locally available point cloud files at runtime from the specified directory in the config.
    The directory should contain a subfolder named :code:`unprocessed`.
    Inside this folder, there should be three subfolders named train, val, and test, which represent
    the manual split of the dataset into training, validation, and test sets.

    The preprocessed point cloud files are stored in :code:`preprocessed_dir`.

    Args:
        unprocessed_dir: Path of the directory in which the unprocessed point cloud files managed by this data
            module are stored.
        preprocessed_dir: Path of the directory in which to store the preprocessed point cloud files created by this
            data module.
        id_to_class: Mapping of numeric class IDs to class names for the unprocessed files. Defaults to :code:`None`.
        classes_with_instance_labels: A dictionary defining the semantic classes for which instance labels are
            available. Defaults to :code:`None`.
        classes_to_drop: Names of classes for which the points should be removed during preprocessing. Defaults to
            :code:`None`.
        class_order: List of class names after preprocessing defining the order in which to arrange the classes.
            Defaults to :code:`None`.
        semantic_segmentation_target_column: Name of the point cloud column containing the class IDs for semantic
            segmentation.
        unprocessed_semantic_segmentation_target_column: Name of the point cloud column in the input point cloud
            containing the class IDs for semantic segmentation. Defaults to :code:`None`.
        columns: Names of the point cloud columns to be kept during preprocessing. If set to :code:`None`, all point
            cloud columns are kept. Point coordinates are always kept. Defaults to :code:`None`.
        columns_to_normalize: Names of the point cloud columns to be normalized to the range :math:`[0, 1]` during
            preprocessing.
        downsampling_voxel_size: Voxel size to be used for voxel-based downsampling. Defaults to :code:`None`, which
            means that the point clouds are not downsampled.
        voxel_downsampling_point_aggregation: Point aggregation mode used during voxel downsampling:
            :code:`"nearest_neighbor"` | :code:`"random"`.
        features_to_add: Names of geometric point features to be computed during preprocessing.
        instance_segmentation_target_column: Name of the point cloud column containing the instance IDs for instance
            segmentation.
        unprocessed_instance_segmentation_target_column: Name of the point cloud column in the input point cloud
            containing the instance IDs for instance segmentation. Defaults to :code:`None`.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to :code:`-1`.
        unlabeled_instance_id: ID assigned to points without instance labels. Defaults to :code:`-2`.
        unlabeled_class_id: ID assigned to points without semantic labels. Defaults to :code:`-1`.
        unprocessed_unlabeled_class_ids: IDs assigned to points without semantic labels in the input point cloud.
            Defaults to :code:`None`.
        unprocessed_invalid_instance_id: ID assigned to points in the input point cloud that do not belong to any
            instance. Defaults to :code:`None`.
        unprocessed_unlabeled_instance_id: ID assigned to points without instance labels in the input point cloud.
            Defaults to :code:`None`.
        num_processes: Number of worker processes to be used for data preparation steps that can be parallelized over
            multiple processes. Defaults to 4.
        overwrite_cache: Whether previously preprocessed and cached files should be ignored and overwritten. Defaults to
            :code:`False`.
        remap_classes: A dictionary defining which classes should be renamed or aggregated during preprocessing. The
            keys of the dictionary are the names of the renamed or aggregated class and the values are lists of original
            class names. Defaults to :code:`None`.
        seed: Random seed to be used for data shuffling. Defaults to :code:`None`, which means that random processes are
            not seeded.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals
        self,
        unprocessed_dir: Union[str, Path],
        preprocessed_dir: Union[str, Path],
        *,
        id_to_class: Optional[Dict[int, str]] = None,
        classes_with_instance_labels: Optional[Dict[str, List[str]]] = None,
        classes_to_drop: Optional[List[str]] = None,
        class_order: Optional[List[str]] = None,
        semantic_segmentation_target_column: str = "classification",
        unprocessed_semantic_segmentation_target_column: Optional[str] = None,
        columns: Optional[List[str]] = None,
        columns_to_normalize: Optional[List[str]] = None,
        downsampling_voxel_size: Optional[float] = None,
        voxel_downsampling_point_aggregation: Literal["nearest_neighbor", "random"] = "nearest_neighbor",
        features_to_add: Optional[List[Literal["verticality"]]] = None,
        instance_segmentation_target_column: str = "instance_id",
        unprocessed_instance_segmentation_target_column: Optional[str] = None,
        invalid_instance_id: int = -1,
        unlabeled_instance_id: int = -2,
        unlabeled_class_id: int = -1,
        unprocessed_unlabeled_class_ids: Optional[List[int]] = None,
        unprocessed_invalid_instance_id: Optional[int] = None,
        unprocessed_unlabeled_instance_id: Optional[int] = None,
        num_processes: int = 4,
        overwrite_cache: bool = False,
        remap_classes: Optional[Dict[str, List[str]]] = None,
        seed: Optional[int] = None,
        **kwargs,  # pylint: disable=unused-argument
    ) -> None:
        self.unprocessed_id_to_class = id_to_class if id_to_class is not None else {}
        self.unprocessed_classes_with_instance_labels = (
            classes_with_instance_labels if classes_with_instance_labels is not None else {}
        )
        self.unprocessed_unlabeled_class_ids = unprocessed_unlabeled_class_ids
        self.unprocessed_invalid_instance_id = unprocessed_invalid_instance_id
        self.unprocessed_unlabeled_instance_id = unprocessed_unlabeled_instance_id

        super().__init__(
            unprocessed_dir,
            preprocessed_dir,
            classes_to_drop=classes_to_drop,
            class_order=class_order,
            semantic_segmentation_target_column=semantic_segmentation_target_column,
            columns=columns,
            columns_to_normalize=columns_to_normalize,
            downsampling_voxel_size=downsampling_voxel_size,
            voxel_downsampling_point_aggregation=voxel_downsampling_point_aggregation,
            features_to_add=features_to_add,
            instance_segmentation_target_column=instance_segmentation_target_column,
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            unlabeled_class_id=unlabeled_class_id,
            num_processes=num_processes,
            overwrite_cache=overwrite_cache,
            remap_classes=remap_classes,
        )
        self._seed = seed
        self.unprocessed_semantic_segmentation_target_column = unprocessed_semantic_segmentation_target_column
        self.unprocessed_instance_segmentation_target_column = unprocessed_instance_segmentation_target_column

        self.preprocess()

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        return self.unprocessed_id_to_class

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available. They keys of the
            dictionary are the class names, which either can be the name of an existing semantic classes of the dataset
            or a newly introduced name for a class that results from the aggregation of several semantic classes. The
            values of the dictionary are lists of semantic class names that form the aggregated classes.
        """

        return self.unprocessed_classes_with_instance_labels

    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return self.unprocessed_semantic_segmentation_target_column

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """
        return self.unprocessed_instance_segmentation_target_column

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does
        not contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        return self.unprocessed_unlabeled_class_ids

    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset does
            not contain labels for instance segmentation, :code:`None` is returned.
        """

        return self.unprocessed_invalid_instance_id

    def _unprocessed_unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        return self.unprocessed_unlabeled_instance_id

    def _get_file_paths(self, split_name: str) -> List[Path]:
        """
        Collects all valid point cloud files under the given directory.

        Args:
            split_name: String that is one of 'train', 'val', 'test'

        Returns:
            Valid point cloud file paths.
        """

        split_dir = self._unprocessed_dir / split_name

        if not split_dir.exists():
            return []

        reader = PointCloudReader()
        supported_extensions = reader.supported_file_formats()
        valid_files = []

        for file_path in split_dir.rglob("*"):
            if file_path.is_file():
                if file_path.suffix[1:].lower() in supported_extensions:
                    valid_files.append(file_path)

        return valid_files

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        return self._get_file_paths("train")

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return self._get_file_paths("val")

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        return self._get_file_paths("test")
