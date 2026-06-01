"""TreeLearn data module."""

import os
from pathlib import Path
from typing import cast, Dict, List, Literal, Optional, Union

import numpy as np
from pointtorch import PointCloud
from pointtorch.io import download_file
from ._point_cloud_data_module import PointCloudDataModule


class TreeLearnDataModule(PointCloudDataModule):
    """
    Data module representing the TreeLarn dataset described in the paper `Henrich, Jonathan, et al. "TreeLearn: A \
    Comprehensive Deep Learning Method for Segmenting Individual Trees from Forest Point Clouds." arXiv preprint \
    arXiv:2309.08471 (2023). <https://arxiv.org/abs/2309.08471>`__.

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
        use_automatic_labels: Wether the automatically labeled data should be included in the dataset. Defaults to
            :code:`False`.
        use_voxelized_test_set: Whether the voxelized variant of the test set from the original paper should be
            used. Defaults to :code:`False`.
    """

    files = {
        "A1N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69800?gbrecs=true",
            "size": 216254537,
            "labels": "automatic",
        },
        "A1W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69801?gbrecs=true",
            "size": 216006463,
            "labels": "automatic",
        },
        "G1N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69802?gbrecs=true",
            "size": 149167899,
            "labels": "automatic",
        },
        "G1W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69803?gbrecs=true",
            "size": 271588468,
            "labels": "automatic",
        },
        "G2N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69804?gbrecs=true",
            "size": 239915598,
            "labels": "automatic",
        },
        "G2W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69805?gbrecs=true",
            "size": 218863568,
            "labels": "automatic",
        },
        "G3N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69807?gbrecs=true",
            "size": 208454567,
            "labels": "automatic",
        },
        "G3W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69806?gbrecs=true",
            "size": 262417950,
            "labels": "automatic",
        },
        "G4N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69808?gbrecs=true",
            "size": 199393586,
            "labels": "automatic",
        },
        "G4W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69809?gbrecs=true",
            "size": 297928900,
            "labels": "automatic",
        },
        "L1N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69810?gbrecs=true",
            "size": 245794519,
            "labels": "automatic",
        },
        "L2N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69811?gbrecs=true",
            "size": 202213266,
            "labels": "automatic",
        },
        "L2W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69812?gbrecs=true",
            "size": 261323135,
            "labels": "automatic",
        },
        "LG1.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69990?gbrecs=true",
            "size": 125110187,
            "labels": "automatic",
        },
        "LG2.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69991?gbrecs=true",
            "size": 223724725,
            "labels": "automatic",
        },
        "LG3.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69992?gbrecs=true",
            "size": 207517197,
            "labels": "automatic",
        },
        "O1N.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69813?gbrecs=true",
            "size": 139627682,
            "labels": "automatic",
        },
        "O1W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69814?gbrecs=true",
            "size": 257634192,
            "labels": "automatic",
        },
        "L1W.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69817?gbrecs=true",
            "size": 345945010,
            "labels": "manual",
        },
        "L1W_voxelized01.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69818?gbrecs=true",
            "size": 155205464,
            "labels": "manual",
        },
        "evaluated_trees.txt": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69993?gbrecs=true",
            "size": 574,
        },
        "plot7_cut.laz": {
            "url": "https://data.goettingen-research-online.de/api/access/datafile/69986?gbrecs=true",
            "size": 21955376,
            "labels": "none",
        },
    }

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
        use_automatic_labels: bool = False,
        use_voxelized_test_set: bool = False,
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

        self._use_automatic_labels = use_automatic_labels
        self._use_voxelized_test_set = use_voxelized_test_set
        self.preprocess()

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset.
        """

        self._download()

    def _download(self) -> None:
        """
        Downloads and unzips the TreeLearn dataset.

        Raises:
            RuntimeError: If downloading or unzipping the downloaded files fails.
        """
        name = self.__class__.__name__.removesuffix("DataModule")

        for file_name, file_info in TreeLearnDataModule.files.items():
            file_path = self._unprocessed_dir / file_name

            if file_path.exists() and os.path.getsize(file_path) == file_info["size"]:
                continue

            download_file(
                cast(str, file_info["url"]),
                file_path,
                progress_bar=True,
                progress_bar_desc=f"Download {file_name} from {name} dataset",
            )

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

        return "treeID"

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
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does
        not contain unlabeled points for instance segmentation, :code:`None` should be returned.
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

        if self._use_automatic_labels:
            train_paths = []
            for file_name, file_info in TreeLearnDataModule.files.items():
                if file_info.get("label") == "automatic":
                    train_paths.append(Path(self._unprocessed_dir) / file_name)
            return train_paths

        return []

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        The dataset does not contain a dedicated validation set. Therefore, this method returns an empty list. When
        training on the automatically labeled data, the test set may be used for validation.

        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return []

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        if self._use_voxelized_test_set:
            return [Path(self._unprocessed_dir) / "L1W_voxelized01.laz"]
        return [Path(self._unprocessed_dir) / "L1W.laz"]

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
