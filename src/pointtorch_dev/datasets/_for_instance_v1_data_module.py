"""FOR-InstanceV1 data module."""

__all__ = ["ForInstanceV1DataModule"]

import os
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas
from sklearn.model_selection import train_test_split

from pointtorch.core import read, PointCloud
from pointtorch.io import download_file, unzip
from pointtorch.operations.numpy import fit_oriented_bounding_box
from ._point_cloud_data_module import PointCloudDataModule


class ForInstanceV1DataModule(PointCloudDataModule):
    """
    Data module representing the FOR-InstanceV! dataset described in the paper
    `Stefano Puliti, Grant Pearse, Peter Surový, Luke Wallace, Markus Hollaus, Maciej Wielgosz, and Rasmus Astrup.
    "FOR-instance: a UAV laser scanning benchmark dataset for semantic and instance segmentation of individual trees."
    arXiv preprint arXiv:2309.01279. 2023. <https://arxiv.org/abs/2309.01279>`__

    Args:
        unprocessed_dir: Path of the directory in which to store the unprocessed point cloud files managed by this data
            module.
        preprocessed_dir: Path of the directory in which to store the preprocessed point cloud files created by this
            data module.
        buffer_width: Width of the buffer region to use when splitting a point cloud into training and validation parts.
            Defaults to 2.5 m.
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
        seed: Random seed to be used for data shuffling. Defaults to :code:`None`, which means that random processes are
            not seeded. Defaults to 42.
        val_size: Percentage of the files provided for method development that should be used for validation.
        drop_unlabeled_instances: Whether trees points without instance labels should be removed from the dataset.
        url: Url from which the dataset can be downloaded.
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
        remap_classes: Optional[Dict[str, List[str]]] = None,
        seed: Optional[int] = 42,
        train_val_split: Literal["random", "original", "original_modified"] = "random",
        val_size: float = 0.25,
        drop_unlabeled_instances: bool = True,
        url: str = "https://zenodo.org/records/8287792/files/FORinstance_dataset.zip",
        **kwargs,  # pylint: disable=unused-argument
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
        self._buffer_width = buffer_width
        self._url = url
        self._seed = seed
        self._train_val_split = train_val_split
        self._val_size = val_size
        self._train_files: List[str] = []
        self._val_files: List[str] = []
        self._test_files: List[str] = []
        self._drop_unlabeled_instances = drop_unlabeled_instances

        self.preprocess()

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        return {
            0: "Unclassified",  # treated as unlabeled points when class is not dropped
            1: "Low vegetation",
            2: "Terrain",
            3: "Out points",  # treated as unlabeled points when class is not dropped
            4: "Stem",
            5: "Live branches",
            6: "Woody branches",
        }

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available. They keys of the
            dictionary are the class names, which either can be the name of an existing semantic classes of the dataset
            or a newly introduced name for a class that results from the aggregation of several semantic classes. The
            values of the dictionary are lists of semantic class names that form the aggregated classes.
        """

        return {"Tree": ["Stem", "Live branches", "Woody branches"]}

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

        return "treeID"

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        unprocessed_unlabeled_class_ids: List[int] = []
        unprocessed_class_to_id = self._unprocessed_class_to_id()

        if self._classes_to_drop is None or "Unclassified" not in self._classes_to_drop:
            unprocessed_unlabeled_class_ids.append(unprocessed_class_to_id["Unclassified"])

        if self._classes_to_drop is None or "Out points" not in self._classes_to_drop:
            unprocessed_unlabeled_class_ids.append(unprocessed_class_to_id["Out points"])

        if len(unprocessed_unlabeled_class_ids) > 0:
            return unprocessed_unlabeled_class_ids

        return None

    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset does
        not contain labels for instance segmentation, :code:`None` is returned.
        """

        return 0

    def _unprocessed_unlabeled_instance_id(self) -> int | None:
        """
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """

        if (
            self._drop_unlabeled_instances
            and self._classes_to_drop is not None
            and "Unclassified" in self._classes_to_drop
            and "Out points" in self._classes_to_drop
        ):
            return None
        return -1

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """

        return {
            "CULS/plot_1_annotated.las": 61767583,
            "CULS/plot_2_annotated.las": 134168067,
            "CULS/plot_3_annotated.las": 104887879,
            "NIBIO/plot_1_annotated.las": 210030051,
            "NIBIO/plot_2_annotated.las": 211158675,
            "NIBIO/plot_3_annotated.las": 222702459,
            "NIBIO/plot_4_annotated.las": 242024349,
            "NIBIO/plot_5_annotated.las": 219393237,
            "NIBIO/plot_6_annotated.las": 191157771,
            "NIBIO/plot_7_annotated.las": 207641091,
            "NIBIO/plot_8_annotated.las": 221338299,
            "NIBIO/plot_9_annotated.las": 218207157,
            "NIBIO/plot_10_annotated.las": 170788485,
            "NIBIO/plot_11_annotated.las": 229500663,
            "NIBIO/plot_12_annotated.las": 283183251,
            "NIBIO/plot_13_annotated.las": 241401147,
            "NIBIO/plot_16_annotated.las": 196571787,
            "NIBIO/plot_17_annotated.las": 248044983,
            "NIBIO/plot_18_annotated.las": 248944983,
            "NIBIO/plot_19_annotated.las": 254229315,
            "NIBIO/plot_21_annotated.las": 210487803,
            "NIBIO/plot_22_annotated.las": 229198587,
            "NIBIO/plot_23_annotated.las": 221882307,
            "RMIT/test.las": 12153263,
            "RMIT/train.las": 50429545,
            "SCION/plot_31_annotated.las": 101236993,
            "SCION/plot_35_annotated.las": 108265507,
            "SCION/plot_39_annotated.las": 64079787,
            "SCION/plot_61_annotated.las": 122035371,
            "SCION/plot_87_annotated.las": 112584833,
            "TUWIEN/test.las": 95762531,
            "TUWIEN/train.las": 317891921,
        }

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset and splits into training, validation, and test subsets.
        """

        if not self.is_downloaded():
            self._download()

        self._split_train_val()

    def _download(self) -> None:
        """
        Downloads and unzips the FOR-Instance dataset.

        Raises:
            RuntimeError: If downloading or unzipping the downloaded files fails.
        """

        name = self.__class__.__name__.removesuffix("DataModule")
        zip_file_path = self._unprocessed_dir / "for_instance.zip"
        download_file(self._url, zip_file_path, progress_bar_desc=f"Download {name} dataset")
        unzip(zip_file_path, self._unprocessed_dir, progress_bar_desc=f"Extract {name} dataset")

    def _split_train_val(self):  # pylint: disable=too-many-locals
        """
        Splits the files of the FOR-Instance dataset provided for method development into a training set and a
        validation set.

        """
        split = pandas.read_csv(self._unprocessed_dir / "data_split_metadata.csv")

        new_split = []

        if self._train_val_split in ["original", "original_modified"]:
            new_split.append(
                pandas.DataFrame(
                    [
                        {"path": "CULS/plot_1_annotated.las", "folder": "CULS", "split": "train"},
                        {"path": "NIBIO/plot_10_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "NIBIO/plot_11_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "NIBIO/plot_12_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "NIBIO/plot_21_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "NIBIO/plot_3_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "NIBIO/plot_4_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "NIBIO/plot_6_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "NIBIO/plot_7_annotated.las", "folder": "NIBIO", "split": "train"},
                        {"path": "SCION/plot_39_annotated.las", "folder": "SCION", "split": "train"},
                        {"path": "SCION/plot_87_annotated.las", "folder": "SCION", "split": "train"},
                        {"path": "CULS/plot_3_annotated.las", "folder": "CULS", "split": "val"},
                        {"path": "NIBIO/plot_13_annotated.las", "folder": "NIBIO", "split": "val"},
                        {"path": "NIBIO/plot_19_annotated.las", "folder": "NIBIO", "split": "val"},
                        {"path": "NIBIO/plot_16_annotated.las", "folder": "NIBIO", "split": "val"},
                        {"path": "NIBIO/plot_2_annotated.las", "folder": "NIBIO", "split": "val"},
                        {"path": "NIBIO/plot_8_annotated.las", "folder": "NIBIO", "split": "val"},
                        {"path": "NIBIO/plot_9_annotated.las", "folder": "NIBIO", "split": "val"},
                        {"path": "SCION/plot_35_annotated.las", "folder": "SCION", "split": "val"},
                    ]
                )
            )
        if self._train_val_split == "original":
            new_split.append(
                pandas.DataFrame(
                    [
                        {"path": "RMIT/train.las", "folder": "RMIT", "split": "train"},
                        {"path": "TUWIEN/train.las", "folder": "TUWIEN", "split": "train"},
                    ]
                )
            )
        elif self._train_val_split == "original_modified":
            for file_path, folder in [("RMIT/train.las", "RMIT"), ("TUWIEN/train.las", "TUWIEN")]:
                train_file_name, val_file_name = self.split_file(
                    file_path, test_size=self._val_size, buffer_width=self._buffer_width
                )
                new_split.append(
                    pandas.DataFrame(
                        [
                            {"path": train_file_name, "folder": folder, "split": "train"},
                            {"path": val_file_name, "folder": folder, "split": "val"},
                        ]
                    )
                )

        if self._train_val_split == "random":
            for subset in split["folder"].unique():
                subset_files = split.loc[split["path"].str.startswith(subset)]
                dev_files = subset_files.loc[subset_files["split"] == "dev"]

                # some files listed in data_split_metadata.csv are not included in the public dataset
                file_exists = np.zeros(len(dev_files), dtype=bool)
                for idx, file in enumerate(list(dev_files["path"])):
                    file_exists[idx] = (self._unprocessed_dir / file).exists()
                dev_files = dev_files[file_exists]

                if len(dev_files) == 0:
                    continue

                if len(dev_files) == 1:
                    dev_file = dev_files.iloc[0]
                    train_file_name, val_file_name = self.split_file(
                        dev_file["path"], test_size=self._val_size, buffer_width=self._buffer_width
                    )
                    train_file = dev_file.to_dict()
                    train_file["path"] = train_file_name
                    train_file["split"] = "train"

                    val_file = dev_file.to_dict()
                    val_file["path"] = val_file_name
                    val_file["split"] = "val"

                    new_split.append(pandas.DataFrame([train_file, val_file]))
                else:
                    train_files, val_files = train_test_split(
                        dev_files, test_size=self._val_size, random_state=self._seed
                    )
                    train_files["split"] = "train"
                    val_files["split"] = "val"
                    new_split.append(train_files)
                    new_split.append(val_files)

        test_files = split.loc[split["split"] == "test"]
        file_exists = np.zeros(len(test_files), dtype=bool)
        for idx, file in enumerate(list(test_files["path"])):
            file_exists[idx] = (self._unprocessed_dir / file).exists()
        test_files = test_files[file_exists]

        new_split.append(test_files)

        new_split_df = pandas.concat(new_split)
        self._train_files = new_split_df.loc[new_split_df["split"] == "train", "path"]
        self._val_files = new_split_df.loc[new_split_df["split"] == "val", "path"]
        self._test_files = new_split_df.loc[new_split_df["split"] == "test", "path"]

    def split_file(self, file_path: str, test_size: float, buffer_width: float) -> Tuple[str, str]:
        """
        Splits a file into two parts, one for training and one for validation. The split axis is perpendicular to the
        first principal component of the xy-coordinates, the direction with the largest spatial extent. If
        :code:`buffer_width` is set, a buffer region is inserted between the training and validation parts.

        Args:
            file_path: Path of the file to split relativ to :code:`self._unprocessed_dir`.
            test_size: Percentage of the point cloud that should be used for testing.
            buffer_width: Width of the buffer region.

        Returns:
            Path of the training file and the test file relative to :code:`self._unprocessed_dir`.
        """

        train_size_str = f"{round(1 - self._val_size,3):0.2f}".split(".")[-1]
        val_size_str = f"{round(self._val_size,3):0.2f}".split(".")[-1]
        train_file_name = ".".join(file_path.split(".")[:-1]) + f"_train_{train_size_str}." + file_path.split(".")[-1]
        val_file_name = ".".join(file_path.split(".")[:-1]) + f"_val_{val_size_str}." + file_path.split(".")[-1]

        if (self._unprocessed_dir / train_file_name).exists() and (self._unprocessed_dir / train_file_name).exists():
            return train_file_name, val_file_name

        point_cloud = read(self._unprocessed_dir / file_path)
        bounding_box, _, transformed_coords = fit_oriented_bounding_box(point_cloud.xyz(), dim=2)

        split_fraction = 1 - test_size

        train_point_cloud = point_cloud[
            transformed_coords[:, 0] <= bounding_box.min[0] + bounding_box.extent()[0] * split_fraction - buffer_width
        ]
        val_point_cloud = point_cloud[
            transformed_coords[:, 0] > bounding_box.min[0] + bounding_box.extent()[0] * split_fraction + buffer_width
        ]

        out_file_path = self._unprocessed_dir / train_file_name
        os.makedirs(out_file_path.parent, exist_ok=True)
        train_point_cloud.to(out_file_path)

        out_file_path = self._unprocessed_dir / val_file_name
        os.makedirs(out_file_path.parent, exist_ok=True)
        val_point_cloud.to(out_file_path)

        return train_file_name, val_file_name

    def _custom_preprocessing(  # pylint: disable=too-many-locals
        self, point_cloud: PointCloud, file_id: str
    ) -> PointCloud:
        """
        Custom preprocessing step that runs the following preprocessing steps:
            - | If :code:`drop_unlabeled_instances` (constructor argument) is :code:`True`, tree points without
            | instance labels are also removed. Otherwise their instance ID is updated to mark them as unlabeled
            | instances.

         Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID of the point cloud to preprocess.

         Returns:
            The preprocessed point cloud.
        """
        unprocessed_class_to_id = self._unprocessed_class_to_id()

        unlabeled_classes = ["Unclassified", "Out points"]
        tree_classes = ["Stem", "Live branches", "Woody branches"]

        unlabeled_class_ids = [unprocessed_class_to_id[class_name] for class_name in unlabeled_classes]
        tree_class_ids = [unprocessed_class_to_id[class_name] for class_name in tree_classes]

        trees_without_instance_labels_mask = np.logical_and(
            point_cloud[self._unprocessed_instance_segmentation_target_column()]
            == self._unprocessed_invalid_instance_id(),
            point_cloud[self._unprocessed_semantic_segmentation_target_column()].isin(tree_class_ids),
        )

        if self._drop_unlabeled_instances:

            point_cloud = point_cloud.loc[~trees_without_instance_labels_mask]

            if len(point_cloud) == 0:
                raise ValueError("The point cloud is empty after dropping instances without instance labels.")
        else:
            point_cloud.loc[
                trees_without_instance_labels_mask, self._unprocessed_instance_segmentation_target_column()
            ] = self._unprocessed_unlabeled_instance_id()

        unlabeled_mask = point_cloud[self._unprocessed_semantic_segmentation_target_column()].isin(unlabeled_class_ids)

        point_cloud.loc[unlabeled_mask, self._unprocessed_instance_segmentation_target_column()] = (
            self._unprocessed_unlabeled_instance_id()
        )

        return point_cloud

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        return [Path(self._unprocessed_dir) / file for file in self._train_files]

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return [Path(self._unprocessed_dir) / file for file in self._val_files]

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        return [Path(self._unprocessed_dir) / file for file in self._test_files]
