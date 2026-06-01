"""FOR-instanceV2 data module."""

__all__ = ["ForInstanceV2DataModule"]

import os
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

from pointtorch.io import download_file, unzip
from ._point_cloud_data_module import PointCloudDataModule


class ForInstanceV2DataModule(PointCloudDataModule):
    """
    Data module representing the FOR-instanceV2 dataset described in the paper `Xiang, Binbin, et al. "ForestFormer3D: \
    A Unified Framework for End-to-End Segmentation of Forest LiDAR 3D Point Clouds." arXiv preprint arXiv:2506.16991 \
    (2025). <https://doi.org/10.48550/arXiv.2506.16991>`__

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
        remap_classes: A dictionary defining which classes should be renamed or aggregated during preprocessing. The
            keys of the dictionary are the names of the renamed or aggregated class and the values are lists of original
            class names.
        url_train_val: Url from which the training and validation data of the dataset can be downloaded.
        url_test: Url from which the test data of the dataset can be downloaded.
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
        url_train_val: str = "https://zenodo.org/records/16742708/files/train_val_data.zip?download=1",
        url_test: str = "https://zenodo.org/records/16742708/files/test_data.zip?download=1",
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
        self._urls = {
            "train_val": url_train_val,
            "test": url_test,
        }

        self.preprocess()

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        return {
            1: "Ground",
            2: "Wood",
            3: "Leaf",
        }

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available. They keys of the
            dictionary are the class names, which either can be the name of an existing semantic classes of the dataset
            or a newly introduced name for a class that results from the aggregation of several semantic classes. The
            values of the dictionary are lists of semantic class names that form the aggregated classes.
        """

        return {"Tree": ["Wood", "Leaf"]}

    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "semantic_seg"

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "treeID"

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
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
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        return None

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """

        return {
            "train_val_data/Yuchen_2023_dls_merged_230209_panoptic_val.ply": 7200607,
            "train_val_data/Yuchen_2023_dls_merged_230209_panoptic_train.ply": 59030528,
            "train_val_data/TUWIEN_TUWIEN_train_train.ply": 116278768,
            "train_val_data/SCION_SCION_plot_87_annotated_train.ply": 49035228,
            "train_val_data/SCION_SCION_plot_39_annotated_train.ply": 30041628,
            "train_val_data/SCION_SCION_plot_35_annotated_val.ply": 46453848,
            "train_val_data/RMIT_RMIT_train_train.ply": 25372288,
            "train_val_data/NIBIO2_NIBIO2_plot61_annotated_train.ply": 7669707,
            "train_val_data/NIBIO2_NIBIO2_plot59_annotated_val.ply": 6252107,
            "train_val_data/NIBIO2_NIBIO2_plot57_annotated_train.ply": 8681467,
            "train_val_data/NIBIO2_NIBIO2_plot56_annotated_train.ply": 7493287,
            "train_val_data/NIBIO2_NIBIO2_plot55_annotated_train.ply": 9212067,
            "train_val_data/NIBIO2_NIBIO2_plot54_annotated_val.ply": 7346607,
            "train_val_data/NIBIO2_NIBIO2_plot51_annotated_train.ply": 9038947,
            "train_val_data/NIBIO2_NIBIO2_plot50_annotated_train.ply": 9366127,
            "train_val_data/NIBIO2_NIBIO2_plot47_annotated_val.ply": 12134447,
            "train_val_data/NIBIO2_NIBIO2_plot46_annotated_train.ply": 8319107,
            "train_val_data/NIBIO2_NIBIO2_plot45_annotated_train.ply": 6259887,
            "train_val_data/NIBIO2_NIBIO2_plot44_annotated_val.ply": 7927747,
            "train_val_data/NIBIO2_NIBIO2_plot43_annotated_train.ply": 10147347,
            "train_val_data/NIBIO2_NIBIO2_plot42_annotated_train.ply": 11614847,
            "train_val_data/NIBIO2_NIBIO2_plot41_annotated_val.ply": 10886907,
            "train_val_data/NIBIO2_NIBIO2_plot40_annotated_train.ply": 13533027,
            "train_val_data/NIBIO2_NIBIO2_plot39_annotated_train.ply": 11013807,
            "train_val_data/NIBIO2_NIBIO2_plot38_annotated_train.ply": 7152727,
            "train_val_data/NIBIO2_NIBIO2_plot33_annotated_train.ply": 11182507,
            "train_val_data/NIBIO2_NIBIO2_plot31_annotated_train.ply": 6586607,
            "train_val_data/NIBIO2_NIBIO2_plot28_annotated_train.ply": 10438067,
            "train_val_data/NIBIO2_NIBIO2_plot25_annotated_train.ply": 12580327,
            "train_val_data/NIBIO2_NIBIO2_plot26_annotated_train.ply": 13199447,
            "train_val_data/NIBIO2_NIBIO2_plot24_annotated_train.ply": 9577947,
            "train_val_data/NIBIO2_NIBIO2_plot23_annotated_train.ply": 12390607,
            "train_val_data/NIBIO2_NIBIO2_plot22_annotated_train.ply": 10162887,
            "train_val_data/NIBIO2_NIBIO2_plot21_annotated_train.ply": 11873427,
            "train_val_data/NIBIO2_NIBIO2_plot20_annotated_train.ply": 11199267,
            "train_val_data/NIBIO2_NIBIO2_plot16_annotated_train.ply": 8783927,
            "train_val_data/NIBIO2_NIBIO2_plot14_annotated_train.ply": 12580287,
            "train_val_data/NIBIO2_NIBIO2_plot13_annotated_val.ply": 8541387,
            "train_val_data/NIBIO2_NIBIO2_plot12_annotated_train.ply": 7801207,
            "train_val_data/NIBIO2_NIBIO2_plot9_annotated_train.ply": 8413467,
            "train_val_data/NIBIO2_NIBIO2_plot8_annotated_train.ply": 7655367,
            "train_val_data/NIBIO2_NIBIO2_plot2_annotated_train.ply": 8238367,
            "train_val_data/NIBIO_NIBIO_plot_21_annotated_train.ply": 43740828,
            "train_val_data/NIBIO_NIBIO_plot_19_annotated_val.ply": 44152168,
            "train_val_data/NIBIO_NIBIO_plot_16_annotated_val.ply": 43432748,
            "train_val_data/NIBIO_NIBIO_plot_13_annotated_val.ply": 46154548,
            "train_val_data/NIBIO_NIBIO_plot_12_annotated_train.ply": 61709448,
            "train_val_data/NIBIO_NIBIO_plot_11_annotated_train.ply": 60722748,
            "train_val_data/NIBIO_NIBIO_plot_10_annotated_train.ply": 31616668,
            "train_val_data/NIBIO_NIBIO_plot_9_annotated_val.ply": 35671088,
            "train_val_data/NIBIO_NIBIO_plot_8_annotated_val.ply": 43003628,
            "train_val_data/NIBIO_NIBIO_plot_7_annotated_train.ply": 32159948,
            "train_val_data/NIBIO_NIBIO_plot_6_annotated_train.ply": 32716348,
            "train_val_data/NIBIO_NIBIO_plot_4_annotated_train.ply": 43774048,
            "train_val_data/NIBIO_NIBIO_plot_3_annotated_train.ply": 46376928,
            "train_val_data/NIBIO_NIBIO_plot_2_annotated_val.ply": 49439208,
            "train_val_data/NIBIO_MLS_MLS_Plot_107_panoptic_train.ply": 61359368,
            "train_val_data/NIBIO_MLS_MLS_Plot_82_panoptic_train.ply": 30270148,
            "train_val_data/NIBIO_MLS_MLS_Plot_57_panoptic_train.ply": 78289748,
            "train_val_data/NIBIO_MLS_MLS_Plot_56_panoptic_train.ply": 70076428,
            "train_val_data/NIBIO_MLS_MLS_burumPlot_2_panoptic_val.ply": 8427647,
            "train_val_data/CULS_CULS_plot_3_annotated_val.ply": 44456608,
            "train_val_data/CULS_CULS_plot_1_annotated_train.ply": 29798448,
            "train_val_data/BlueCat_RN_merged_trees_val.ply": 1123296709,
            "train_val_data/BlueCat_RN_merged_trees_train.ply": 8147660650,
            "test_data/Yuchen_2023_dls_merged_230209_panoptic_test.ply": 3959467,
            "test_data/TUWIEN_TUWIEN_test_test.ply": 28031388,
            "test_data/SCION_SCION_plot_61_annotated_test.ply": 45068948,
            "test_data/SCION_SCION_plot_31_annotated_test.ply": 44837328,
            "test_data/RMIT_RMIT_test_test.ply": 5208967,
            "test_data/NIBIO2_NIBIO2_plot60_annotated_test.ply": 6396667,
            "test_data/NIBIO2_NIBIO2_plot58_annotated_test.ply": 4852947,
            "test_data/NIBIO2_NIBIO2_plot53_annotated_test.ply": 8831047,
            "test_data/NIBIO2_NIBIO2_plot52_annotated_test.ply": 5254447,
            "test_data/NIBIO2_NIBIO2_plot49_annotated_test.ply": 9465687,
            "test_data/NIBIO2_NIBIO2_plot48_annotated_test.ply": 7932267,
            "test_data/NIBIO2_NIBIO2_plot35_annotated_test.ply": 10625487,
            "test_data/NIBIO2_NIBIO2_plot34_annotated_test.ply": 8166627,
            "test_data/NIBIO2_NIBIO2_plot32_annotated_test.ply": 7194867,
            "test_data/NIBIO2_NIBIO2_plot27_annotated_test.ply": 12093987,
            "test_data/NIBIO2_NIBIO2_plot15_annotated_test.ply": 9787527,
            "test_data/NIBIO2_NIBIO2_plot10_annotated_test.ply": 8596247,
            "test_data/NIBIO2_NIBIO2_plot6_annotated_test.ply": 7838547,
            "test_data/NIBIO2_NIBIO2_plot3_annotated_test.ply": 8316727,
            "test_data/NIBIO2_NIBIO2_plot1_annotated_test.ply": 8373747,
            "test_data/NIBIO_NIBIO_plot_23_annotated_test.ply": 46577128,
            "test_data/NIBIO_NIBIO_plot_22_annotated_test.ply": 45841448,
            "test_data/NIBIO_NIBIO_plot_18_annotated_test.ply": 42230768,
            "test_data/NIBIO_NIBIO_plot_17_annotated_test.ply": 53210148,
            "test_data/NIBIO_NIBIO_plot_5_annotated_test.ply": 36823028,
            "test_data/NIBIO_NIBIO_plot_1_annotated_test.ply": 47334348,
            "test_data/NIBIO_MLS_MLS_burumPlot_2_panoptic_test.ply": 16676347,
            "test_data/CULS_CULS_plot_2_annotated_test.ply": 51601928,
            "test_data/BlueCat_RN_merged_trees_test.ply": 810774029,
        }

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset and splits into training, validation, and test subsets.
        """

        self._download()

    def _download(self) -> None:
        """
        Downloads and unzips the FOR-Instance dataset.

        Raises:
            RuntimeError: If downloading or unzipping the downloaded files fails.
        """

        name = self.__class__.__name__.removesuffix("DataModule")
        for subset_name, url in self._urls.items():
            is_downloaded = True
            for file, file_size in self._file_sizes().items():
                if file.startswith(f"{subset_name}_data"):
                    file_path = self._unprocessed_dir / file
                    if not file_path.exists() or os.path.getsize(file_path) != file_size:
                        is_downloaded = False

            if is_downloaded:
                continue

            zip_file_path = self._unprocessed_dir / f"{subset_name}_data.zip"
            download_file(url, zip_file_path, progress_bar_desc=f"Download {name} ({subset_name}) dataset")
            unzip(zip_file_path, self._unprocessed_dir, progress_bar_desc=f"Extract {name} ({subset_name}) dataset")
            zip_file_path.unlink()

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        return [
            Path(self._unprocessed_dir) / file
            for file in self._file_sizes()
            if Path(file).stem.endswith("_train")  # pylint: disable=no-member
        ]

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return [
            Path(self._unprocessed_dir) / file
            for file in self._file_sizes()
            if Path(file).stem.endswith("_val")  # pylint: disable=no-member
        ]

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        return [
            Path(self._unprocessed_dir) / file
            for file in self._file_sizes()
            if Path(file).stem.endswith("_test")  # pylint: disable=no-member
        ]
