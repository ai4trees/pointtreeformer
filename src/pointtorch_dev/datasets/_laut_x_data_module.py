"""LAUTx data module."""

__all__ = ["LautXDataModule"]

import os
from pathlib import Path
import shutil
from typing import cast, Dict, List, Literal, Optional, Union

import numpy as np
from pointtorch import PointCloud
from pointtorch.io import download_file, unzip
from ._point_cloud_data_module import PointCloudDataModule


class LautXDataModule(PointCloudDataModule):
    """
    Data module representing the LAUTx dataset described in the paper `Tockner, Andreas, et al. "Automatic Tree Crown
    Segmentation Using Dense Forest Point Clouds from Personal Laser Scanning (PLS)." International Journal of Applied
    Earth Observation and Geoinformation 114 (2022): 103025. <https://doi.org/10.1016/j.jag.2022.103025>`__.

    Args:
        unprocessed_dir: Path of the directory in which to store the unprocessed point cloud files managed by this
            data module.
        preprocessed_dir: Path of the directory in which to store the preprocessed point cloud files created by this
            data module.
        classes_to_drop: Names of classes for which the points should be removed during preprocessing. Defaults to
            :code:`None`.
        class_order: List of class names after preprocessing defining the order in which to arrange the classes.
            Defaults to :code:`None`.
        semantic_segmentation_target_column: Name of the point cloud column containing the class IDs for semantic
            segmentation.
        columns: Names of the point cloud columns to be kept during preprocessing. If set to `None`, all point cloud
            columns are kept. Point coordinates are always kept. Defaults to `None`.
        columns_to_normalize: Names of the point cloud columns to be normalized to the range :math:`[0, 1]` during
            preprocessing.
        downsampling_voxel_size: Voxel size to be used for voxel-based downsampling. Defaults to :code:`None`, which
            means that the point clouds are not downsampled.
        voxel_downsampling_point_aggregation: Point aggregation mode used during voxel downsampling:
            :code:`"nearest_neighbor"` | :code:`"random"`.
        features_to_add: Names of geometric point features to be computed during preprocessing.
        instance_segmentation_target_column: Name of the point cloud column containing the instance IDs for instance
            segmentation.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        unlabeled_instance_id: ID assigned to points without instance labels. Defaults to `-2`.
        unlabeled_class_id: ID assigned to points without semantic labels. Defaults to `-1`.
        num_processes: Number of worker processes to be used for data preparation steps that can be parallelized
            over multiple processes. Defaults to 4.
        overwrite_cache: Whether previously preprocessed and cached files should be ignored and overwritten.
            Defaults to :code:`False`.
        remap_classes: A dictionary defining which classes should be renamed or aggregated during preprocessing. The
            keys of the dictionary are the names of the renamed or aggregated class and the values are lists of
            original class names.
        split: How to split the dataset into training, validation, and test data: Either a dictionary or a literal can
            be provided. The dictionary defines how to split the dataset into training, validation and test sets. The
            dictionary must contain the keys :code:`"train"`, :code:`"val"`, and :code:`"test"` and the values must be
            names of files included in the dataset. Alternatively, the following literals are possible:
            :code:`"all_test"`: All files are used for testing | :code:`train_val_test`: Two plots are used for
            training, validation, and testing respectively.
        url: Url from which the dataset can be downloaded.

    Raises:
        ValueError: If :code:`split` is a dictionary and contains invalid keys or values.
        ValueError: If :code:`split` is a literal and the literal value is invalid.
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
        split: Union[Literal["all_test", "train_val_test"], Dict[str, List[str]]] = "all_test",
        url: str = "https://zenodo.org/records/16910335/files/PLS_manual_segmentation_complete_point_clouds.zip?"
        "download=1",
    ) -> None:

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

        if isinstance(split, Dict):
            invalid_split_keys = np.setdiff1d(list(split.keys()), ["train", "val", "test"])

            if len(invalid_split_keys) > 0:
                raise ValueError(f"Split contains invalid keys: {invalid_split_keys}.")

            split_values = []
            for x in split.values():
                split_values.extend(x)
            invalid_split_values = np.setdiff1d(split_values, ["p1", "p2", "p4", "p10", "p12", "p14"])

            if len(invalid_split_values) > 0:
                raise ValueError(f"Split contains invalid values: {invalid_split_values}.")
        else:
            if split == "all_test":
                split = {"train": [], "val": [], "test": ["p1", "p2", "p4", "p10", "p12", "p14"]}
            elif split == "train_val_test":
                split = {"train": ["p1", "p2"], "val": ["p4", "p10"], "test": ["p12", "p14"]}
            else:
                raise ValueError(f"Invalid split: {split}.")

        self._split = split
        self._url = url
        self.preprocess()

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """

        return {
            "p1.laz": 654046242,
            "p2.laz": 448614973,
            "p4.laz": 949007051,
            "p10.laz": 509547171,
            "p12.laz": 556470031,
            "p14.laz": 374083575,
        }

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset.
        """

        if not self.is_downloaded():
            self._download()

    def _download(self) -> None:
        """
        Downloads and unzips the TreeLearn dataset.

        Raises:
            RuntimeError: If downloading or unzipping the downloaded files fails.
        """
        name = self.__class__.__name__.removesuffix("DataModule")

        zip_file_path = self._unprocessed_dir / "LAUTx.zip"

        download_file(
            cast(str, self._url),
            zip_file_path,
            progress_bar=True,
            progress_bar_desc=f"Download {name} dataset",
        )
        unzip(zip_file_path, self._unprocessed_dir, progress_bar_desc=f"Extract {name}, file_name dataset")
        for file_name in self._file_sizes():
            shutil.move(
                self._unprocessed_dir / "PLS_manual_segmentation_complete_point_clouds" / file_name,
                self._unprocessed_dir / file_name,
            )
        shutil.rmtree(self._unprocessed_dir / "PLS_manual_segmentation_complete_point_clouds")
        os.remove(zip_file_path)

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        return {
            2: "Non-tree",
            3: "Unlabeled",
            4: "Tree",
        }

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available. They keys of the
            dictionary are the class names, which either can be the name of an existing semantic classes of the dataset
            or a newly introduced name for a class that results from the aggregation of several semantic classes. The
            values of the dictionary are lists of semantic class names that form the aggregated classes.
        """

        return {"Tree": ["Tree"]}

    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "classification"

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "treeIDv2"

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does
        not contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        return [self._unprocessed_class_to_id()["Unlabeled"]]

    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset does
            not contain labels for instance segmentation, :code:`None` is returned.
        """

        return 0

    def _unprocessed_unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        if self._classes_to_drop is not None and "Unlabeled" in self._classes_to_drop:
            return None

        return -1

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        The dataset only includes automatically labeled data. Therefore, this method returns an empty list when
        :code:`use_automatic_labels` is :code:`False`.

        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        return [(self._unprocessed_dir / file_name).with_suffix(".laz") for file_name in self._split["train"]]

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        The dataset does not contain a dedicated validation set. Therefore, this method returns an empty list. When
        training on the automatically labeled data, the test set may be used for validation.

        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return [(self._unprocessed_dir / file_name).with_suffix(".laz") for file_name in self._split["val"]]

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        return [(self._unprocessed_dir / file_name).with_suffix(".laz") for file_name in self._split["test"]]

    def _custom_preprocessing(  # pylint: disable=too-many-locals
        self, point_cloud: PointCloud, file_id: str
    ) -> PointCloud:
        """
        Custom preprocessing step that runs the following preprocessing steps:
            - | Tree points without instance labels are marked as unlabeled instances.

         Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID of the point cloud to preprocess.

         Returns:
            The preprocessed point cloud.
        """
        if self._classes_to_drop is None or "Unlabeled" not in self._classes_to_drop:
            unprocessed_class_to_id = self._unprocessed_class_to_id()

            unlabeled_class_id = unprocessed_class_to_id["Unlabeled"]

            trees_without_instance_labels_mask = np.logical_and(
                point_cloud[self._unprocessed_instance_segmentation_target_column()]
                == self._unprocessed_invalid_instance_id(),
                point_cloud[self._unprocessed_semantic_segmentation_target_column()] == unlabeled_class_id,
            )

            point_cloud.loc[
                trees_without_instance_labels_mask, self._unprocessed_instance_segmentation_target_column()
            ] = self._unprocessed_unlabeled_instance_id()

        return point_cloud
