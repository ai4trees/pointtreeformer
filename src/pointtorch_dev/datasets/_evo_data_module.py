"""Evo data module."""

__all__ = ["EvoDataModule"]

from pathlib import Path
from typing import cast, Dict, List, Literal, Optional, Union

import numpy as np
from pointtorch import PointCloud, read
from pointtorch.io import download_file, unzip
from pointtorch.operations.numpy import fit_oriented_bounding_box
from rich.console import Console

from ._point_cloud_data_module import PointCloudDataModule


class EvoDataModule(PointCloudDataModule):
    """
    Data module representing the dataset described in the paper `Kaijaluoto, Risto, et al. "Semantic Segmentation of
    Point Cloud Data Using Raw Laser Scanner Measurements and Deep Neural Networks." ISPRS Open Journal of
    Photogrammetry and Remote Sensing 3 (2022): 100011. <https://doi.org/10.1016/j.ophoto.2021.100011>`__

    Args:
        unprocessed_dir: Path of the directory in which to store the unprocessed point cloud files managed by this
            data module.
        preprocessed_dir: Path of the directory in which to store the preprocessed point cloud files created by this
            data module.
        buffer_width: Width of the buffer region to use when splitting a point cloud into training and validation parts.
            Only used when :code:`split` is :code:`"plotwise"`. Defaults to 2.5 m.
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
        split: How to split the dataset into training, validation, and test data: :code:`"original"`: The dataset is
            split as proposed in the original paper: the first plot is split into training, validation, and test parts,
            and the second plot is used only for testing. This splitting is based on scan lines, and the training and
            validation sets overlap spatially in this case. | :code:`"plotwise`: The first plot is split into a training
            set and a validation set, and the second plot is used for testing. To split the first plot, the oriented
            bounding box of the labeled tree points is computed and split along its longer side. The splitting point is
            defined by :code:`val_size`. To minimize data leakage between the training and validation sets, points
            within a buffer of width :code:`buffer_width` around the splitting border are discarded. Defaults to
            :code:`"plotwise"`.
        remap_classes: A dictionary defining which classes should be renamed or aggregated during preprocessing. The
            keys of the dictionary are the names of the renamed or aggregated class and the values are lists of
            original class names.
        val_size: Percentage of the plot used for training and validation that should be used for validation. Defaults
            to 0.25. Only used when :code:`split` is :code:`"plotwise"`.

    Raises:
        ValueError: If :code:`split` is invalid.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals
        self,
        unprocessed_dir: Union[str, Path],
        preprocessed_dir: Union[str, Path],
        *,
        buffer_width: float = 2.5,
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
        split: Literal["original", "plotwise"] = "plotwise",
        remap_classes: Optional[Dict[str, List[str]]] = None,
        val_size: float = 0.25,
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

        if split not in ["original", "plotwise"]:
            raise ValueError(f"Invalid split for Evo dataset: {split}.")

        self._buffer_width = buffer_width
        self._split = split
        self._val_size = val_size

        self.preprocess()

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """
        return {
            "plot_a.ply": 5435919897,
            "plot_b.ply": 3293927786,
        }

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset and splits it into training, validation, and test sets.
        """

        if not self.is_downloaded():
            self._download()

        self._split_dataset()

    def _download(self) -> None:
        """
        Downloads and unzips the dataset.

        Raises:
            RuntimeError: If downloading or unzipping the downloaded files fails.
        """
        name = self.__class__.__name__.removesuffix("DataModule")

        zip_file_path = self._unprocessed_dir / f"{name}.zip"

        console = Console()
        console.print(
            f"In order to download the {name} dataset, you must open [link="
            "https://etsin.fairdata.fi/dataset/81e2f3ad-ed88-4dd5-9f59-401d30fac7de/data]Fairdata.fi[/link] "
            "in your browser and generate a download URL."
        )
        zip_url = input("Download URL: ")

        download_file(
            zip_url,
            zip_file_path,
            progress_bar=True,
            progress_bar_desc=f"Download {name} dataset",
        )
        unzip(zip_file_path, self._unprocessed_dir, progress_bar_desc=f"Extract {name} dataset")
        zip_file_path.unlink()

    def _split_dataset(self) -> None:
        if self._split == "original":
            train_path = self._unprocessed_train_file_paths()[0]
            val_path = self._unprocessed_val_file_paths()[0]
            test_path = self._unprocessed_test_file_paths()[0]

            if not train_path.exists() or not val_path.exists() or not test_path.exists():
                point_cloud = read(self._unprocessed_dir / "plot_a.ply")

            if not train_path.exists():
                train_set = cast(
                    PointCloud,
                    point_cloud.loc[point_cloud["data_split"] == 0],  # pylint: disable=possibly-used-before-assignment
                )
                train_set.to(train_path)

            if not val_path.exists():
                val_set = cast(PointCloud, point_cloud.loc[point_cloud["data_split"] == 1])
                val_set.to(val_path)

            if not test_path.exists():
                test_set = cast(PointCloud, point_cloud.loc[point_cloud["data_split"] == 2])
                test_set.to(test_path)
        else:
            train_path = self._unprocessed_train_file_paths()[0]
            val_path = self._unprocessed_val_file_paths()[0]

            if not train_path.exists() or not val_path.exists():
                point_cloud = read(self._unprocessed_dir / "plot_a.ply")

                labeled_points = cast(
                    PointCloud,
                    point_cloud[point_cloud[self._unprocessed_semantic_segmentation_target_column()].isin([4, 5])],
                )

                bounding_box, transformation_matrix, _ = fit_oriented_bounding_box(labeled_points.xyz(), dim=2)
                transformed_coords = np.matmul(transformation_matrix, (point_cloud.xyz()).T).T

                train_point_cloud = point_cloud[
                    transformed_coords[:, 0]
                    <= bounding_box.min[0] + bounding_box.extent()[0] * (1 - self._val_size) - self._buffer_width
                ]
                train_point_cloud.to(train_path)

                val_point_cloud = point_cloud[
                    transformed_coords[:, 0]
                    > bounding_box.min[0] + bounding_box.extent()[0] * (1 - self._val_size) + self._buffer_width
                ]
                val_point_cloud.to(val_path)

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        return {
            0: "Unlabeled",  # treated as unlabeled points when class is not dropped
            2: "Ground",
            3: "Understorey",
            4: "Tree trunk",
            5: "Tree foliage",
            6: "Non-natural",
            18: "Noise",  # treated as unlabeled points when class is not dropped
        }

    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "gt_class"

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available. They keys of the
            dictionary are the class names, which either can be the name of an existing semantic classes of the dataset
            or a newly introduced name for a class that results from the aggregation of several semantic classes. The
            values of the dictionary are lists of semantic class names that form the aggregated classes.
        """

        return {}

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return None

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does
        not contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        unprocessed_unlabeled_class_ids: List[int] = []
        unprocessed_class_to_id = self._unprocessed_class_to_id()

        if self._classes_to_drop is None or "Unlabeled" not in self._classes_to_drop:
            unprocessed_unlabeled_class_ids.append(unprocessed_class_to_id["Unlabeled"])

        if self._classes_to_drop is None or "Noise" not in self._classes_to_drop:
            unprocessed_unlabeled_class_ids.append(unprocessed_class_to_id["Noise"])

        if len(unprocessed_unlabeled_class_ids) > 0:
            return unprocessed_unlabeled_class_ids

        return None

    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset does
            not contain labels for instance segmentation, :code:`None` is returned.
        """

        return None

    def _unprocessed_unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        return None

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        if self._split == "plotwise":
            return [
                self._unprocessed_dir / f"plot_a_train_{self._split}_val_size={np.round(self._val_size, 2)}_buffer="
                f"{np.round(self._buffer_width, 2)}.laz"
            ]

        return [self._unprocessed_dir / f"plot_a_train_{self._split}.laz"]

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        if self._split == "plotwise":
            return [
                self._unprocessed_dir / f"plot_a_val_{self._split}_val_size={np.round(self._val_size, 2)}_buffer="
                f"{np.round(self._buffer_width, 2)}.laz"
            ]

        return [self._unprocessed_dir / f"plot_a_val_{self._split}.laz"]

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        if self._split == "plotwise":
            return [self._unprocessed_dir / "plot_b.ply"]

        return [self._unprocessed_dir / "plot_a_test_original.laz", self._unprocessed_dir / "plot_b.ply"]
