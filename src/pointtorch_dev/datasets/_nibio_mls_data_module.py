"""NIBIO MLS data module."""

__all__ = ["NibioMlsDataModule"]

from pathlib import Path
import shutil
from typing import cast, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd
from pointtorch import PointCloud, read
from pointtorch.io import download_file, unzip
from ._point_cloud_data_module import PointCloudDataModule


class NibioMlsDataModule(PointCloudDataModule):
    """
    Data module representing the NIBIO MLS dataset described in the paper `Wielgosz, Maciej, et al. "SegmentAnyTree: \
    A Sensor and Platform Agnostic Deep Learning Model for Tree Segmentation Using Laser Scanning Data." Remote \
    Sensing of Environment 313 (2024): 114367. <https://doi.org/10.1016/j.rse.2024.114367>`__

    Args:
        unprocessed_dir: Path of the directory in which to store the unprocessed point cloud files managed by this data
            module.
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
        num_processes: Number of worker processes to be used for data preparation steps that can be parallelized over
            multiple processes. Defaults to 4.
        overwrite_cache: Whether previously preprocessed and cached files should be ignored and overwritten. Defaults to
            :code:`False`.
        split_vegetation_class: Whether the "Vegetation" class of the dataset should be split into the classes
            "Low vegetation" and "Crown". If set to :code:`True`, all points from the "Vegetation" class that have a
            tree instance label, are labels as "Crown". Defaults to :code:`True`.
        remap_classes: A dictionary defining which classes should be renamed or aggregated during preprocessing. The
            keys of the dictionary are the names of the renamed or aggregated class and the values are lists of original
            class names.
        exclude_partial_instances_threshold: The dataset consists of scans of circular forest plots, which are divided
            into quarters and distributed across the training, validation, and test sets. Because of this division, some
            point cloud files contain partial instances. This threshold can be used to filter out these instances if the
            percentage of a given instance's total points included in a point cloud file is below the threshold. If set
            to :code:`None`, no such filtering is applied. Defaults to `0.6`.
        exclude_partial_instances_subsets: Subsets of the dataset (:code:`"train"`, :code:`"val"`, :code:`"test"`) for
            which partial instances should be filtered out based on :code:`exclude_partial_instances_threshold`.
            Defaults to :code:`None`, which means that the filtering is applied to the training and validation data.
        url: Url from which the dataset can be downloaded.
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
        split_vegetation_class: bool = True,
        exclude_partial_instances_threshold: Optional[float] = 0.6,
        exclude_partial_instances_subsets: Optional[List[Literal["train", "val", "test"]]] = None,
        url: str = "https://zenodo.org/records/12754726/files/NIBIO_MLS.zip?download=1",
    ) -> None:
        self._split_vegetation_class = split_vegetation_class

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
        self._exclude_partial_instances_threshold = exclude_partial_instances_threshold
        self._exclude_partial_instances_subsets: List[Literal["train", "val", "test"]]
        if exclude_partial_instances_subsets is None:
            self._exclude_partial_instances_subsets = ["train", "val"]
        else:
            self._exclude_partial_instances_subsets = exclude_partial_instances_subsets
        self._preprocessing_settings["exclude_partial_instances_threshold"] = self._exclude_partial_instances_threshold
        self._preprocessing_settings["exclude_partial_instances_subsets"] = self._exclude_partial_instances_subsets
        self._preprocessing_settings["split_vegetation_class"] = self._split_vegetation_class
        self._url = url

        self.preprocess()

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        if self._split_vegetation_class:
            return {
                1: "Ground",
                2: "Low vegetation",
                3: "Lying deadwood",
                4: "Stem",
                5: "Crown",  # includes branches and leaves
            }

        return {
            1: "Ground",
            2: "Vegetation",  # includes branches, leaves, and low vegetation
            3: "Lying deadwood",
            4: "Stem",
        }

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available. They keys of the
            dictionary are the class names, which either can be the name of an existing semantic classes of the dataset
            or a newly introduced name for a class that results from the aggregation of several semantic classes. The
            values of the dictionary are lists of semantic class names that form the aggregated classes.
        """

        if self._split_vegetation_class:
            return {"Tree": ["Stem", "Crown"]}

        return {"Tree": ["Vegetation", "Stem"]}

    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "label"

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "treeID"

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does
        not contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        return None

    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset does
            not contain labels for instance segmentation, :code:`None` is returned.
        """

        return 0

    def _unprocessed_unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does
        not contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """
        if self._split_vegetation_class:
            return None

        return -1

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """

        return {
            "train/burum2_tile_-75_-25.las": 6144425,
            "train/burum2_tile_-75_0.las": 21961583,
            "train/Plot104_tile_0_-25.las": 19068307,
            "train/Plot104_tile_0_0.las": 26216739,
            "train/Plot107_tile_0_-25.las": 30135791,
            "train/Plot107_tile_0_0.las": 30889901,
            "train/plot56_tile_0_-25.las": 23331623,
            "train/plot56_tile_0_0.las": 41256257,
            "train/plot57_tile_0_-25.las": 38883887,
            "train/plot57_tile_0_0.las": 51397871,
            "train/plot67_tile_0_-25.las": 172632503,
            "train/plot67_tile_0_0.las": 226758939,
            "train/plot70_tile_0_-25.las": 23213757,
            "train/plot70_tile_0_0.las": 35127833,
            "train/Plot71_tile_0_-25.las": 226676183,
            "train/Plot71_tile_0_0.las": 260784745,
            "train/plot72_tile_0_-25.las": 35487519,
            "train/plot72_tile_0_0.las": 35858323,
            "train/plot73_tile_0_-25.las": 125632661,
            "train/plot73_tile_0_0.las": 238482041,
            "train/plot82_tile_0_-25.las": 8182289,
            "train/plot82_tile_0_0.las": 9748839,
            "train/plot83_tile_0_-25.las": 16485089,
            "train/plot83_tile_0_0.las": 20670285,
            "train/plot84_tile_0_-25.las": 411233623,
            "train/plot84_tile_0_0.las": 290103829,
            "train/plot85_tile_0_-25.las": 16918827,
            "train/plot85_tile_0_0.las": 36396611,
            "train/plot86_tile_0_-25.las": 34518587,
            "train/plot86_tile_0_0.las": 29760049,
            "train/Plot89_tile_0_-25.las": 14789509,
            "train/Plot89_tile_0_0.las": 16112075,
            "val/burum2_tile_-100_0.las": 7368809,
            "val/Plot104_tile_-25_0.las": 26962189,
            "val/Plot107_tile_-25_0.las": 31001957,
            "val/plot56_tile_-25_0.las": 39545555,
            "val/plot57_tile_-25_0.las": 42148379,
            "val/plot67_tile_-25_0.las": 240537031,
            "val/plot70_tile_-25_0.las": 35872399,
            "val/Plot71_tile_-25_0.las": 256333261,
            "val/plot72_tile_-25_0.las": 16413417,
            "val/plot73_tile_-25_0.las": 208493873,
            "val/plot82_tile_-25_0.las": 12234851,
            "val/plot83_tile_-25_0.las": 42139891,
            "val/plot84_tile_-25_0.las": 325582795,
            "val/plot85_tile_-25_0.las": 28794347,
            "val/plot86_tile_-25_0.las": 21474283,
            "val/Plot89_tile_-25_0.las": 16771097,
            "test/burum2_tile_-100_-25.las": 1846775,
            "test/Plot104_tile_-25_-25.las": 22785561,
            "test/Plot107_tile_-25_-25.las": 27375257,
            "test/plot56_tile_-25_-25.las": 30515513,
            "test/plot57_tile_-25_-25.las": 27888077,
            "test/plot67_tile_-25_-25.las": 231834663,
            "test/plot70_tile_-25_-25.las": 42086477,
            "test/Plot71_tile_-25_-25.las": 279632237,
            "test/plot72_tile_-25_-25.las": 26103859,
            "test/plot73_tile_-25_-25.las": 174557327,
            "test/plot82_tile_-25_-25.las": 17467145,
            "test/plot83_tile_-25_-25.las": 34020385,
            "test/plot84_tile_-25_-25.las": 350961109,
            "test/plot85_tile_-25_-25.las": 16507631,
            "test/plot86_tile_-25_-25.las": 38993633,
            "test/Plot89_tile_-25_-25.las": 14413401,
        }

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset and splits into training, validation, and test subsets.
        """

        if not self.is_downloaded():
            self._download()

    def _download(self) -> None:
        """
        Downloads and unzips the dataset.

        Raises:
            RuntimeError: If downloading or unzipping the downloaded files fails.
        """

        name = self.__class__.__name__.removesuffix("DataModule")
        zip_file_path = self._unprocessed_dir / "NIBIO_MLS.zip"
        download_file(self._url, zip_file_path, progress_bar_desc=f"Download {name} dataset")
        unzip(zip_file_path, self._unprocessed_dir, progress_bar_desc=f"Extract {name} dataset")
        zip_file_path.unlink()
        for subset in ["train", "val", "test"]:
            shutil.move(
                self._unprocessed_dir / "NIBIO_MLS" / subset,
                self._unprocessed_dir / subset,
            )

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        return [Path(self._unprocessed_dir) / file for file in self._file_sizes() if file.startswith("train/")]

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return [Path(self._unprocessed_dir) / file for file in self._file_sizes() if file.startswith("val/")]

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        return [Path(self._unprocessed_dir) / file for file in self._file_sizes() if file.startswith("test/")]

    def _custom_preprocessing(  # pylint: disable=too-many-locals
        self, point_cloud: PointCloud, file_id: str
    ) -> PointCloud:
        """
        Custom preprocessing step that runs the following preprocessing steps:
             - | It splits the "Vegetation" class into "Low vegetation" and "Crown" if :code:`split_vegetation_class`
               | (constructor argument) is :code:`True`.
             - | It filters out incomplete instances if :code:`exclude_partial_instances_threshold` (constructor
               | argument) is a value greater than zero.

         Args:
             point_cloud: Point cloud to preprocess.
             file_id: ID of the point cloud to preprocess.

         Returns:
             The point cloud.
        """
        semantic_segmentation_target = point_cloud[self._unprocessed_semantic_segmentation_target_column()]
        instance_segmentation_target = point_cloud[self._unprocessed_instance_segmentation_target_column()]
        vegetation_class_id = 2

        if self._split_vegetation_class:
            crown_class_id = 5
            point_cloud.loc[
                np.logical_and(
                    semantic_segmentation_target == vegetation_class_id,
                    instance_segmentation_target != self._unprocessed_invalid_instance_id(),
                ),
                self._unprocessed_semantic_segmentation_target_column(),
            ] = crown_class_id
        else:
            stem_class_id = 4

            # mark low vegetation as unlabeled tree instances
            point_cloud.loc[
                np.logical_and(
                    np.isin(semantic_segmentation_target, [vegetation_class_id, stem_class_id]),
                    instance_segmentation_target == self._unprocessed_invalid_instance_id(),
                ),
                self._unprocessed_instance_segmentation_target_column(),
            ] = cast(int, self._unprocessed_unlabeled_instance_id())

        if self._exclude_partial_instances_threshold is not None:
            subset = Path(file_id).parent.stem
            if subset not in self._exclude_partial_instances_subsets:
                return point_cloud
            plot = Path(file_id).stem.split("_", maxsplit=1)[0]  # pylint: disable=no-member

            files_of_same_plot = [file for file in self._file_sizes() if plot in file]
            point_clouds = [
                read(self._unprocessed_dir / file) if file != file_id else point_cloud for file in files_of_same_plot
            ]

            full_point_cloud = cast(PointCloud, pd.concat(point_clouds))
            full_instance_ids = full_point_cloud[self._unprocessed_instance_segmentation_target_column()].to_numpy()

            instance_ids, instance_sizes = np.unique(
                point_cloud[self._unprocessed_instance_segmentation_target_column()].to_numpy(),
                return_counts=True,
                sorted=False,
            )

            for instance_id, instance_size in zip(instance_ids, instance_sizes):
                if instance_id == self._unprocessed_invalid_instance_id():
                    continue

                full_instance_size = (full_instance_ids == instance_id).sum()

                if instance_size / full_instance_size < self._exclude_partial_instances_threshold:
                    point_cloud.drop(
                        point_cloud.index[
                            point_cloud[self._unprocessed_instance_segmentation_target_column()].to_numpy()
                            == instance_id
                        ],
                        inplace=True,
                    )
                    point_cloud.reset_index()

        return point_cloud
