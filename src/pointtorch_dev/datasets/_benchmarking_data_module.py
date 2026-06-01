"""Benchmarking data module."""

__all__ = ["BenchmarkingDataModule"]

from pathlib import Path
from typing import Any, cast, Dict, List, Literal, Optional, Union

import numpy as np
from pointtree.operations import create_digital_terrain_model, distance_to_dtm
from pointtorch import PointCloud
from pointtorch.io import download_file, unzip

from ._point_cloud_data_module import PointCloudDataModule


class BenchmarkingDataModule(PointCloudDataModule):
    """
    Data module representing the benchmarking dataset described in the paper `Cherlet, Wout, et al. "Benchmarking Tree \
    Instance Segmentation of Terrestrial Laser Scanning Point Clouds." [in review] (2025). \
    <https://doi.org/10.5281/zenodo.14615492>`__. 
    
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
        filter_non_tree_points: Whether a digital terrain model should be fitted to points labeled as "Non-tree", and
            points farther away from the terrain model than :code:`terrain_model_classification_threshold` should be
            marked as unlabeled points for semantic and instance segmentation. Defaults to :code:`True`, as the
            "Non-tree" class of the dataset also includes understory.
        terrain_model_classification_threshold: Maximum absolute distance to the terrain model for a point to be kept
            as terrain when :code:`filter_non_tree_points` is enabled. Defaults to `0.1`.
        terrain_model_grid_resolution: Grid resolution used for the terrain model. Defaults to `0.25`.
        terrain_model_k: Number of nearest neighbors used by the terrain model interpolation. Defaults to `400`.
        terrain_model_power: Distance weighting power used by the terrain model interpolation. Defaults to `1`.
        terrain_model_voxel_size: Optional voxel size used to downsample terrain points before fitting the terrain
            model. Defaults to :code:`None`.
        subset: Subset of the dataset to use: :code:`"litchfield"` | :code:`"ofental"` | :code:`"robsoncreek"` |
            :code:`"wytham"`. Defaults to :code:`None`, which means that all subsets are used.
        litchfield_url: Url from which the Litchfield subset of the dataset can be downloaded.
        ofental_url: Url from which the Ofental subset of the dataset can be downloaded.
        robsoncreek_url: Url from which the Robson Creek subset of the dataset can be downloaded.
        wytham_url: Url from which the Wytham Woods subset of the dataset can be downloaded.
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
        filter_non_tree_points: bool = True,
        terrain_model_classification_threshold: float = 0.1,
        terrain_model_grid_resolution: float = 0.25,
        terrain_model_k: int = 400,
        terrain_model_power: float = 1.0,
        terrain_model_voxel_size: Optional[float] = None,
        subset: Optional[Literal["litchfield", "ofental", "robsoncreek", "wytham"]] = None,
        litchfield_url: str = "https://zenodo.org/records/16875688/files/litchfield.zip?download=1",
        ofental_url: str = "https://zenodo.org/records/16875688/files/ofental.zip?download=1",
        robsoncreek_url: str = "https://zenodo.org/records/16875688/files/robsoncreek.zip?download=1",
        wytham_url: str = "https://zenodo.org/records/16875688/files/wytham.zip?download=1",
    ) -> None:

        self._filter_non_tree_points = filter_non_tree_points
        self._terrain_model_classification_threshold = terrain_model_classification_threshold
        self._terrain_model_kwargs: Dict[str, Any] = {
            "grid_resolution": terrain_model_grid_resolution,
            "k": terrain_model_k,
            "p": terrain_model_power,
            "voxel_size": terrain_model_voxel_size,
        }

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

        self._preprocessing_settings["filter_non_tree_points"] = filter_non_tree_points
        if filter_non_tree_points:
            self._preprocessing_settings["terrain_model_classification_threshold"] = (
                terrain_model_classification_threshold
            )
            self._preprocessing_settings["terrain_model_grid_resolution"] = terrain_model_grid_resolution
            self._preprocessing_settings["terrain_model_k"] = terrain_model_k
            self._preprocessing_settings["terrain_model_power"] = terrain_model_power
            self._preprocessing_settings["terrain_model_voxel_size"] = terrain_model_voxel_size

        if subset is not None:
            if subset not in ["litchfield", "ofental", "robsoncreek", "wytham"]:
                raise ValueError(f"Invalid subset for benchmarking dataset: {subset}.")
            self._subsets = [subset]
        else:
            self._subsets = ["litchfield", "ofental", "robsoncreek", "wytham"]

        self._urls = {
            "litchfield": litchfield_url,
            "ofental": ofental_url,
            "robsoncreek": robsoncreek_url,
            "wytham": wytham_url,
        }

        self.preprocess()

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """

        file_sizes = {
            "litchfield_train.ply": 2739223811,
            "litchfield_val.ply": 951173027,
            "litchfield_test.ply": 947729315,
            "ofental_train.ply": 3667724773,
            "ofental_val.ply": 1341313292,
            "ofental_test.ply": 1331448152,
            "robsoncreek_train.ply": 2023290993,
            "robsoncreek_val.ply": 616255492,
            "robsoncreek_test.ply": 617609032,
            "wytham_train.ply": 2052040293,
            "wytham_val.ply": 609941512,
            "wytham_test.ply": 600327472,
        }
        file_sizes = {
            file_name: file_size
            for file_name, file_size in file_sizes.items()
            if file_name.split("_", maxsplit=1)[0] in self._subsets
        }

        return file_sizes

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset.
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

        zip_file_path = self._unprocessed_dir / f"{name}.zip"

        for subset in self._subsets:
            download_file(
                self._urls[subset],
                zip_file_path,
                progress_bar=True,
                progress_bar_desc=f"Download {name} dataset ({subset.capitalize()})",
            )
            unzip(
                zip_file_path,
                self._unprocessed_dir,
                items=[f"{subset}_train.ply", f"{subset}_val.ply", f"{subset}_test.ply"],
                progress_bar_desc=f"Extract {name} dataset ({subset.capitalize()})",
            )
            zip_file_path.unlink()

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        if self._filter_non_tree_points:
            return {0: "Non-tree", 1: "Tree", 2: "Unlabeled"}

        return {
            0: "Non-tree",
            1: "Tree",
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

        return "semantic"

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "instance"

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        ID assigned to unlabeled points in the unprocessed point cloud files.
        """
        unprocessed_class_to_id = self._unprocessed_class_to_id()

        return [unprocessed_class_to_id["Unlabeled"]] if self._filter_non_tree_points else None

    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset does
            not contain labels for instance segmentation, :code:`None` is returned.
        """

        return 0

    def _unprocessed_unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to unlabeled points in the unprocessed point cloud files.
        """

        return -1 if self._filter_non_tree_points else None

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        return [self._unprocessed_dir / f"{subset}_train.ply" for subset in self._subsets]

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return [self._unprocessed_dir / f"{subset}_val.ply" for subset in self._subsets]

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        return [self._unprocessed_dir / f"{subset}_test.ply" for subset in self._subsets]

    def _custom_preprocessing(
        self, point_cloud: PointCloud, file_id: str  # pylint: disable=unused-argument
    ) -> PointCloud:
        """
        Optionally

        Custom preprocessing step that runs the following preprocessing steps:
            - | If :code:`filter_non_tree_points` (constructor argument) is enabled, terrain points are identified among
              | the non-tree points using the cloth-simulation filtering algorithm and non-terrain points are marked as
              | unlabeled points for semantic and instance segmentation.

         Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID of the point cloud to preprocess.

         Returns:
            The preprocessed point cloud.
        """

        if not self._filter_non_tree_points:
            return point_cloud

        semantic_segmentation_column = self._unprocessed_semantic_segmentation_target_column()
        instance_segmentation_column = self._unprocessed_instance_segmentation_target_column()
        unprocessed_class_to_id = self._unprocessed_class_to_id()

        non_tree_indices = np.flatnonzero(
            point_cloud[semantic_segmentation_column].to_numpy() == unprocessed_class_to_id["Non-tree"]
        )
        non_tree_xyz = point_cloud.xyz()[non_tree_indices]
        if len(non_tree_xyz) == 0:
            return point_cloud

        dtm, dtm_offset = create_digital_terrain_model(non_tree_xyz, **self._terrain_model_kwargs)
        dists_to_dtm = distance_to_dtm(non_tree_xyz, dtm, dtm_offset, self._terrain_model_kwargs["grid_resolution"])
        terrain_mask = np.abs(dists_to_dtm) <= self._terrain_model_classification_threshold

        unlabeled_indices = non_tree_indices[~terrain_mask]
        point_cloud.loc[unlabeled_indices, semantic_segmentation_column] = cast(
            List[int], self._unprocessed_unlabeled_class_ids()
        )[0]
        point_cloud.loc[unlabeled_indices, instance_segmentation_column] = self._unprocessed_unlabeled_instance_id()

        return point_cloud
