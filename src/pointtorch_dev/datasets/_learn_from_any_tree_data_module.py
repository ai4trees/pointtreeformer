"""Dataset that merges multiple forest datasets with heterogenous labels."""

__all__ = ["LearnFromAnyTreeDataModule"]

from dataclasses import asdict
from pathlib import Path
from typing import cast, Dict, List, Literal, Optional, Union

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd

from pointtorch_dev.config.datasets import LearnFromAnyTreeLocalDataModuleConfig

from ._benchmarking_data_module import BenchmarkingDataModule
from ._evo_data_module import EvoDataModule
from ._for_instance_v1_data_module import ForInstanceV1DataModule
from ._for_instance_v2_data_module import ForInstanceV2DataModule
from ._local_data_module import LocalDataModule
from ._nibio_mls_data_module import NibioMlsDataModule
from ._point_cloud_data_module import PointCloudDataModule


class LearnFromAnyTreeDataModule(PointCloudDataModule):
    """
    This is an aggregated dataset that merges multiple forest point cloud datasets with heterogeneous labels. Some
    datasets include only semantic segmentation labels, while others include both semantic and tree instance
    segmentation labels. The semantic segmentation labels differ among the datasets in terms of the classes. Special
    approaches are needed to handle such heterogeneous labels when using this dataset for model training or evaluation.
    For this purpose, the dataset provides the following metadata:

        - The dataset distinguishes between different semantic labeling types. Each labeling type has a string ID.
          Depending on the selected datasets, the following labeling types are available:

          - :code:`"stem_branches"`: terrain, low vegetation, stem, woody branches, live branches
            (subsets with this labeling type: :code:`"for_instance_v1"`). This corresponds to the most detailed set of
            classes.
          - :code:`"stem_crown"`: terrain, low vegetation, stem, crown (subsets with this labeling type:
            :code:`"nibio_mls"`, :code:`"evo"`)
          - :code:`"wood_leaf"`: terrain, wood, leaf (subsets with this labeling type: :code:`"for_instance_v2"`)
          - :code:`"binary"`: non-tree, tree (subsets with this labeling type: :code:`"benchmarking"`)
        - The method :code:`id_to_class_maps()` provides a mapping of class IDs to the names of the semantic classes
          distinguished in each labeling type.
        - The method :code:`class_aggregations` defines the aggregations of the semantic classes used in different
          labeling types.
        - The method :code:`semantic_labeling_types()` provides a dictionary that maps the IDs of the point cloud
          files in the dataset to the type of semantic labels available for that file.

    Args:
        unprocessed_dir: Path of the directory in which to store the unprocessed point cloud files managed by this data
            module.
        preprocessed_dir: Path of the directory in which to store the preprocessed point cloud files created by this
            data module.
        semantic_segmentation_target_column: Name to be given to the point cloud column containing the class IDs for
            semantic segmentation, if the dataset contains such labels. Defaults to :code:`"classification"`.
        downsampling_voxel_size: Voxel size to be used for voxel-based downsampling. Defaults to :code:`None`, which
            means that the point clouds are not downsampled.
        voxel_downsampling_point_aggregation: Point aggregation mode used during voxel downsampling:
            :code:`"nearest_neighbor"` | :code:`"random"`.
        features_to_add: Names of geometric point features to be computed during preprocessing.
        instance_segmentation_target_column: Name to be given to the point cloud column containing the instance IDs for
            instance segmentation, if the dataset contains such labels. Defaults to :code:`"instance_id"`.
        invalid_instance_id: ID to be assigned to points not belonging to any instance. Defaults to `-1`.
        unlabeled_instance_id: ID to be assigned to points without instance labels. Defaults to `-2`.
        unlabeled_class_id: ID to be assigned to points without semantic labels. Defaults to `-1`.
        num_processes: Number of worker processes to be used for data preparation steps that can be parallelized over
            multiple processes. Defaults to 4.
        overwrite_cache: Whether previously preprocessed and cached files should be ignored and overwritten. Defaults to
            :code:`False`.
        subsets: Names of the datasets to include in the merged dataset. Available options:
            :code:`"for_instance_v1"` | :code:`"for_instance_v2"` | :code:`"nibio_mls"` |
            :code:`"benchmarking"` | :code:`"evo"`. At least one dataset subset must be selected.
        local_datasets: List of configurations for local datasets that should be used as additional subsets of the
            merged dataset. Defaults to :code:`None`.

    Raises:
        ValueError: If :code:`subsets` is an empty list.
        ValueError: If :code:`local_datasets` contains multiple datasets with the same name.
        ValueError: If :code:`local_datasets` contains datasets with invalid labeling types.
    """

    def __init__(  # pylint: disable=too-many-locals, too-many-branches
        self,
        unprocessed_dir: Union[str, Path],
        preprocessed_dir: Union[str, Path],
        *,
        semantic_segmentation_target_column: str = "classification",
        downsampling_voxel_size: Optional[float] = None,
        voxel_downsampling_point_aggregation: Literal["nearest_neighbor", "random"] = "nearest_neighbor",
        features_to_add: Optional[List[Literal["verticality"]]] = None,
        instance_segmentation_target_column: str = "instance_id",
        invalid_instance_id: int = -1,
        unlabeled_instance_id: int = -2,
        unlabeled_class_id: int = -1,
        num_processes: int = 4,
        overwrite_cache: bool = False,
        subsets: Optional[
            List[Literal["for_instance_v1", "for_instance_v2", "nibio_mls", "benchmarking", "evo"]]
        ] = None,
        local_datasets: Optional[List[LearnFromAnyTreeLocalDataModuleConfig]] = None,
        **kwargs,  # pylint: disable=unused-argument
    ):
        super().__init__(unprocessed_dir=unprocessed_dir, preprocessed_dir=preprocessed_dir)
        self._unlabeled_class_id = unlabeled_class_id
        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id
        dataset_kwargs = {
            "semantic_segmentation_target_column": semantic_segmentation_target_column,
            "downsampling_voxel_size": downsampling_voxel_size,
            "voxel_downsampling_point_aggregation": voxel_downsampling_point_aggregation,
            "features_to_add": features_to_add,
            "instance_segmentation_target_column": instance_segmentation_target_column,
            "invalid_instance_id": invalid_instance_id,
            "unlabeled_instance_id": unlabeled_instance_id,
            "unlabeled_class_id": unlabeled_class_id,
            "num_processes": num_processes,
            "overwrite_cache": overwrite_cache,
        }

        self._datasets: Dict[str, PointCloudDataModule] = {}
        self._labeling_type_per_dataset = {
            "benchmarking": "binary",
            "evo": "stem_crown",
            "for_instance_v1": "stem_branches",
            "for_instance_v2": "wood_leaf",
            "nibio_mls": "stem_crown",
        }

        if subsets is None:
            subsets = ["for_instance_v2", "benchmarking"]
        elif len(subsets) == 0:
            raise ValueError("An empty list of subsets was provided.")

        if "benchmarking" in subsets:
            self._datasets["benchmarking"] = BenchmarkingDataModule(
                self._unprocessed_dir / "benchmarking",
                self._preprocessed_dir / "benchmarking",
                remap_classes={"non-tree": ["Non-tree"], "tree": ["Tree"]},
                class_order=["non-tree", "tree"],
                filter_non_tree_points=True,
                **dataset_kwargs,  # type: ignore[arg-type]
            )
        if "evo" in subsets:
            self._datasets["evo"] = EvoDataModule(
                self._unprocessed_dir / "evo",
                self._preprocessed_dir / "evo",
                classes_to_drop=["Unlabeled", "Non-natural", "Noise"],
                remap_classes={
                    "terrain": ["Ground"],
                    "low vegetation": ["Understorey"],
                    "stem": ["Tree trunk"],
                    "crown": ["Tree foliage"],
                },
                class_order=["terrain", "low vegetation", "stem", "crown"],
                **dataset_kwargs,  # type: ignore[arg-type]
            )
        if "for_instance_v1" in subsets:
            self._datasets["for_instance_v1"] = ForInstanceV1DataModule(
                self._unprocessed_dir / "for_instance_v1",
                self._preprocessed_dir / "for_instance_v1",
                classes_to_drop=[
                    "Unclassified",
                    "Out points",
                ],
                remap_classes={
                    "terrain": ["Terrain"],
                    "low vegetation": ["Low vegetation"],
                    "stem": ["Stem"],
                    "woody branches": ["Woody branches"],
                    "live branches": ["Live branches"],
                },
                class_order=["terrain", "low vegetation", "stem", "woody branches", "live branches"],
                drop_unlabeled_instances=True,
                **dataset_kwargs,  # type: ignore[arg-type]
            )
        if "for_instance_v2" in subsets:
            self._datasets["for_instance_v2"] = ForInstanceV2DataModule(
                self._unprocessed_dir / "for_instance_v2",
                self._preprocessed_dir / "for_instance_v2",
                remap_classes={
                    "terrain": ["Ground"],
                    "wood": ["Wood"],
                    "leaf": ["Leaf"],
                },
                class_order=["terrain", "wood", "leaf"],
                **dataset_kwargs,  # type: ignore[arg-type]
            )
        if subsets is None or "nibio_mls" in subsets:
            self._datasets["nibio_mls"] = NibioMlsDataModule(
                self._unprocessed_dir / "nibio_mls",
                self._preprocessed_dir / "nibio_mls",
                split_vegetation_class=True,
                # classes that are not actually remapped are included here to keep the classes in the desired order
                remap_classes={
                    "terrain": ["Ground"],
                    "low vegetation": ["Low vegetation", "Lying deadwood"],
                    "stem": ["Stem"],  # Low vegetation can be separated based on treeIDs
                    "crown": ["Crown"],  # Low vegetation can be separated based on treeIDs
                },
                class_order=["terrain", "low vegetation", "stem", "crown"],
                **dataset_kwargs,  # type: ignore[arg-type]
            )
        if local_datasets is not None:
            for local_dataset_config in local_datasets:
                dataset_config = asdict(local_dataset_config)
                dataset_config.update(dataset_kwargs)
                dataset_name = dataset_config.pop("name")
                labeling_type = dataset_config.pop("labeling_type")

                if dataset_name in self._datasets:
                    raise ValueError(f"Dataset name {dataset_name} is already used by another dataset.")

                if labeling_type not in ["stem_branches", "stem_crown", "wood_leaf", "binary"]:
                    raise ValueError(f"Invalid labeling type: {labeling_type}")

                self._labeling_type_per_dataset[dataset_name] = labeling_type

                self._datasets[dataset_name] = LocalDataModule(
                    Path(dataset_config.pop("directory")) / "unprocessed",
                    self._preprocessed_dir / dataset_name,
                    **dataset_config,
                )

        self._labeling_types: List[str] = []

        for dataset_id in self._datasets:
            labeling_type = self._labeling_type_per_dataset[dataset_id]

            if labeling_type not in self._labeling_types:
                self._labeling_types.append(labeling_type)

        labeling_type_priority: List[Literal["stem_branches", "stem_crown", "wood_leaf", "binary"]] = [
            "stem_branches",
            "stem_crown",
            "wood_leaf",
            "binary",
        ]
        self._most_detailed_labeling_type = next(
            labeling_type for labeling_type in labeling_type_priority if labeling_type in self._labeling_types
        )

        self.preprocess()

    # the methods whose names start with "_unprocessed" are just dummy methods since each sub-dataset implements its own
    # preprocessing
    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        return {}

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """

        return []

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        return []

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing. These point clouds do not
            necessarily have to contain ground truth labels.
        """

        return []

    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "classification"

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "treeID"

    def _unprocessed_unlabeled_class_ids(self) -> Optional[List[int]]:
        """
        IDs assigned to points without semantic labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """
        return None

    def unlabeled_class_id(self) -> Optional[int]:
        """
        ID assigned to points without semantic labels. If the dataset does not contain unlabeled points for instance
            segmentation, :code:`None` is returned.
        """

        return self._unlabeled_class_id

    def _unprocessed_invalid_instance_id(self) -> Optional[int]:
        """
        Returns:
            ID assigned to points not belonging to any instance in the unprocessed point cloud files. If the dataset
            does not contain labels for instance segmentation, :code:`None` is returned.
        """

        return -1

    def invalid_instance_id(self) -> Optional[int]:
        """
        ID assigned to points not belonging to any instance. If the dataset does not contain labels for instance
            segmentation, :code:`None` is returned.
        """

        return self._invalid_instance_id

    def _unprocessed_unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels in the unprocessed point cloud files. If the dataset does not
        contain unlabeled points for instance segmentation, :code:`None` should be returned.
        """
        return None

    def unlabeled_instance_id(self) -> Optional[int]:
        """
        ID assigned to points without instance labels. If the dataset does not contain unlabeled points for instance
        segmentation, :code:`None` is returned.
        """
        return self._unlabeled_instance_id

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available in the unprocessed
            files. They keys of the dictionary are the class names, which either can be the name of an existing semantic
            classes of the dataset or a newly introduced name for a class that results from the aggregation of several
            semantic classes. The values of the dictionary are lists of semantic class names that form the aggregated
            classes.
        """

        return {}

    def file_ids(self, subset: Optional[Literal["train", "val", "test"]] = None) -> List[str]:
        """
        Args:
            subset: Subset for which to return the file IDs. If set to :code:`None`, the file IDs of all point cloud
            files included in the data module are returned. Defaults to :code:`None`.

        Returns:
            File IDs of the point cloud files included in the data module in the same order as the paths returned by
            :code:`file_paths()`.
        """

        file_ids = []

        for dataset_name, dataset in self._datasets.items():
            file_ids.extend([f"{dataset_name}/{file_id}" for file_id in dataset.file_ids(subset=subset)])

        return file_ids

    def file_paths(
        self, subset: Optional[Literal["train", "val", "test"]] = None, downsampled: bool = True
    ) -> List[Path]:
        """

        Args:
            subset: Subset for which to return the point cloud file paths. If set to :code:`None`, the paths of all
                preprocessed point cloud files included in the data module are returned. Defaults to :code:`None`.
            downsampled: Whether the path of the downsampled or the full resolution point cloud files is to be returned.
                Defaults to :code:`True`.

        Returns:
            File paths of the preprocessed point cloud files.
        """

        file_paths = []

        for dataset in self._datasets.values():
            file_paths.extend(dataset.file_paths(subset=subset, downsampled=downsampled))

        return file_paths

    def semantic_labeling_types(self) -> Dict[str, str]:
        """
        Returns:
            Mapping of file IDs to the type of semantic labels available for that file.
        """

        labeling_types = {}

        for dataset_name, dataset in self._datasets.items():
            for file_id in dataset.file_ids():
                labeling_types[f"{dataset_name}/{file_id}"] = self._labeling_type_per_dataset[dataset_name]

        return labeling_types

    def class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the preprocessed files.
        """

        return self.id_to_class_maps()[self._most_detailed_labeling_type]

    def id_to_class_maps(self) -> Dict[str, Dict[int, str]]:
        """
        Returns:
            Mappings of numeric class IDs to class names for each labeling type in the preprocessed files. The return
            value is a dictionary where each key is the name of a labeling type and the value is a dictionary containing
            the corresponding mapping of class IDs to class_names.
        """

        id_to_class_maps = {
            "stem_branches": {
                0: "terrain",
                1: "low vegetation",
                2: "stem",
                3: "woody branches",
                4: "live branches",
            },
            "stem_crown": {
                0: "terrain",
                1: "low vegetation",
                2: "stem",
                3: "crown",
            },
            "wood_leaf": {
                0: "terrain",
                1: "wood",
                2: "leaf",
            },
            "binary": {
                0: "non-tree",
                1: "tree",
            },
        }
        id_to_class_maps = {key: value for key, value in id_to_class_maps.items() if key in self._labeling_types}

        return id_to_class_maps

    def class_to_id_maps(self) -> Dict[str, Dict[str, int]]:
        """
        Returns:
            Mapping from semantic class names to their numeric class IDs for each semantic labeling type.
        """
        class_to_id_maps = {}

        for labeling_type, id_to_class_map in self.id_to_class_maps().items():
            class_to_id_maps[labeling_type] = {class_name: class_id for class_id, class_name in id_to_class_map.items()}

        return class_to_id_maps

    def class_aggregations(self) -> Dict[str, Dict[str, List[str]]]:
        """
        Returns:
            A dictionary that, for each semantic labeling type, contains a sub-dictionary defining the aggregation of
            semantic classes used in that labeling type. The keys of these sub-dictionaries are the names of the
            a class aggregating several classes from the most detailed set of classes and the values are lists of the
            names of the aggregated classes.
        """

        class_aggregations: Dict[str, Dict[str, List[str]]]
        if self._most_detailed_labeling_type == "stem_branches":
            class_aggregations = {
                "stem_branches": {},
                "stem_crown": {
                    "crown": ["woody branches", "live branches"],
                },
                "wood_leaf": {"wood": ["stem", "woody branches"], "leaf": ["low vegetation", "live branches"]},
                "binary": {
                    "non-tree": ["terrain", "low vegetation"],
                    "tree": ["stem", "woody branches", "live branches"],
                },
            }
        elif self._most_detailed_labeling_type == "stem_crown":
            class_aggregations = {
                "stem_crown": {},
                "wood_leaf": {"wood": ["stem"], "leaf": ["crown"]},
                "binary": {"non-tree": ["terrain", "low vegetation"], "tree": ["stem", "crown"]},
            }
        elif self._most_detailed_labeling_type == "wood_leaf":
            class_aggregations = {
                "wood_leaf": {},
                "binary": {"non-tree": ["terrain"], "tree": ["wood", "leaf"]},
            }
        else:
            class_aggregations = {
                "binary": {},
            }

        class_to_id_maps = self.class_to_id_maps()
        for labeling_type, class_to_id in class_to_id_maps.items():
            for class_name in class_to_id:
                if class_name not in class_aggregations[labeling_type]:
                    class_aggregations[labeling_type][class_name] = [class_name]

        return {labeling_type: class_aggregations[labeling_type] for labeling_type in self._labeling_types}

    def get_class_remapping(  # pylint: disable=too-many-locals, too-many-branches
        self, label_type: str, other_label_type: str, allow_partial_remapping: bool = False
    ) -> Optional[Dict[str, List[str]]]:
        """
        Computes a class remapping from one semantic labeling type to another.

        Args:
            label_type: Source semantic labeling type.
            other_label_type: Target semantic labeling type to which the source classes should be remapped.
            allow_partial_remapping: Whether partially covered source classes should be included in the remapping. If
                set to :code:`False`, :code:`None` is returned as soon as a source class cannot be fully represented in
                :code:`other_label_type`.

        Returns:
            A dictionary mapping each semantic class name of :code:`label_type` to a list of class names of
            :code:`other_label_type` that together cover the corresponding class.

        Raises:
            ValueError: If :code:`label_type` or :code:`other_label_type` are set to invalid values.
        """
        if label_type not in self._labeling_types:
            raise ValueError(f"No label type '{label_type}' is included in the dataset.")
        if other_label_type not in self._labeling_types:
            raise ValueError(f"No label type '{other_label_type}' is included in the dataset.")

        id_to_class_maps = self.id_to_class_maps()
        id_to_class = id_to_class_maps[label_type]
        other_id_to_class = id_to_class_maps[other_label_type]

        class_aggregations = self.class_aggregations()
        class_aggregation = class_aggregations[label_type]
        other_class_aggregation = class_aggregations[other_label_type]

        new_class_aggregation = {}

        for class_name in id_to_class.values():
            if class_name in class_aggregation:
                subclasses_to_remap = {*class_aggregation[class_name]}
            else:
                subclasses_to_remap = {class_name}

            remapped_subclasses: List[str] = []

            for other_class_name, other_subclass_names in other_class_aggregation.items():
                if set(other_subclass_names).issubset(subclasses_to_remap):
                    remapped_subclasses.append(other_class_name)
                    subclasses_to_remap.difference_update(other_subclass_names)
                    if not subclasses_to_remap:
                        break

            if len(subclasses_to_remap) > 0:
                for other_class_name in other_id_to_class.values():
                    if other_class_name in subclasses_to_remap:
                        remapped_subclasses.append(other_class_name)
                        subclasses_to_remap.remove(other_class_name)
                        if not subclasses_to_remap:
                            break

            if len(subclasses_to_remap) > 0 and not allow_partial_remapping:
                return None

            new_class_aggregation[class_name] = remapped_subclasses

        return new_class_aggregation

    def classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available in the preprocessed
            files. They keys of the dictionary are the class names, which either can be the name of an existing semantic
            classes of the dataset or a newly introduced name for a class that results from the aggregation of several
            semantic classes. The values of the dictionary are lists of semantic class names that form the aggregated
            classes.
        """

        if self._most_detailed_labeling_type == "stem_branches":
            return {"tree": ["stem", "live branches", "woody branches"]}
        if self._most_detailed_labeling_type == "stem_crown":
            return {"tree": ["stem", "crown"]}
        if self._most_detailed_labeling_type == "wood_leaf":
            return {"tree": ["wood", "leaf"]}

        return {"tree": ["tree"]}

    def preprocess(self):
        """
        Preprocesses the dataset. Since the individual datasets already run their preprocessing individually, only the
        point cloud identifiers are updated in this method to include the dataset names.
        """

        for dataset_name, dataset in self._datasets.items():
            for downsampled in (True, False):
                for file_path in dataset.file_paths(downsampled=downsampled):
                    with h5py.File(file_path, "r+") as h5file:
                        identifier = cast(str, h5file.attrs.get("identifier", ""))
                        if not identifier.startswith(dataset_name):
                            h5file.attrs.modify("identifier", f"{dataset_name}/{identifier}")
                            h5file.flush()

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
            - :code:`Dataset`: Name of the dataset.
            - :code:`File`: Identifier of the point cloud.
            - :code:`Subset`: Can contain either the values "train", "val", or "test" and indicates whether a point
              cloud belongs to the training, validation, or test set.
            - :code:`Total`: Total number of points in the point cloud.
            - :code:`<class nanme>`: Number of points assigned to a given class.
            - :code:`Instances`: Number of distinct instances in the point cloud.
        """

        stats = []
        for dataset_name, dataset in self._datasets.items():
            dataset_stats = dataset.statistics(processing=processing)
            dataset_stats["Dataset"] = dataset_name
            dataset_stats["Labeling"] = self._labeling_type_per_dataset[dataset_name]
            dataset_stats = dataset_stats[dataset_stats["File"] != "Total"]
            stats.append(dataset_stats)
        stats_df = pd.concat(stats)
        stats_columns = [col for col in stats_df.columns if col not in ["Dataset", "File", "Subset", "Labeling"]]
        total_stats = stats_df[stats_columns].sum(axis=0)
        total_stats["Dataset"] = "Total"
        total_stats["File"] = "Total"
        total_stats["Subset"] = ""
        total_stats["Labeling"] = ""

        stats_df = pd.concat([stats_df, total_stats.to_frame().T], ignore_index=True)

        return stats_df

    def class_distributions(  # pylint: disable=too-many-locals
        self,
        subset: Optional[Literal["train", "val", "test"]] = None,
        processing: Literal["preprocessed_full_resolution", "preprocessed_downsampled"] = "preprocessed_downsampled",
        include_compatible_labeling_types: bool = False,
        allow_partial_labels: bool = True,
    ) -> Dict[str, npt.NDArray]:
        """
        Computes semantic class distributions for each semantic labeling type.

        Args:
            subset: Dataset subset for which to compute the class distributions. If :code:`None`, class distributions
                are computed over the entire dataset.
            processing: Processing variant for which to compute the class distributions:
                :code:`"preprocessed_full_resolution"`: preprocessed point clouds before downsampling |
                :code:`"preprocessed_downsampled"`: preprocessed point clouds after downsampling.
            include_compatible_labeling_types: Whether classes from other semantic labeling types that can be remapped
                consistently should be included in the class distributions.
            allow_partial_labels: Whether classes from other semantic labeling types that only
                partially cover the target classes should also be included.

        Returns:
            A dictionary that maps each semantic labeling type ID to an array containing the number of points per class.
        """

        stats = self.statistics(processing=processing)

        if subset is not None:
            stats = stats[stats["Subset"] == subset]
            stats = stats[stats["File"] != "Total"]
        else:
            stats = stats[stats["File"] != "Total"]

        class_to_id_maps = self.class_to_id_maps()

        class_distributions = {}

        for labeling_type in self._labeling_types:
            class_to_id = class_to_id_maps[labeling_type]
            class_distribution = np.zeros(len(class_to_id), dtype=np.int64)

            for other_labeling_type in class_to_id_maps:
                covered_classes = set()
                current_stats = stats[stats["Labeling"] == other_labeling_type]
                class_remapping: Optional[Dict[str, List[str]]]
                if labeling_type == other_labeling_type:
                    class_remapping = {class_name: [class_name] for class_name in class_to_id}
                else:
                    if not include_compatible_labeling_types:
                        continue
                    class_remapping = self.get_class_remapping(
                        labeling_type,
                        other_labeling_type,
                        allow_partial_remapping=allow_partial_labels,
                    )

                if class_remapping is None:
                    continue

                for class_name, class_id in class_to_id.items():
                    for subclass_name in class_remapping[class_name]:
                        if subclass_name not in covered_classes:
                            class_distribution[class_id] += current_stats[subclass_name].sum()
                            covered_classes.add(subclass_name)

            class_distributions[labeling_type] = class_distribution

        return class_distributions

    def class_distribution(
        self,
        subset: Optional[Literal["train", "val", "test"]] = None,
        processing: Literal[  # type: ignore[override]
            "preprocessed_full_resolution", "preprocessed_downsampled"
        ] = "preprocessed_downsampled",
    ) -> npt.NDArray:
        r"""
        Args:
            subset: Subset for which to return the class distribution. If set to :code:`None`, the class distributon of
                the entire dataset is returned. Defaults to :code:`None`.
            processing: Processing variant for which to return the class distribution:
                :code:`"preprocessed_full_resolution"`: preprocessed point clouds before downsampling |
                :code:`"preprocessed_downsampled"`: preprocessed point clouds after downsampling.

        Returns:
            Array containing the number of points for each class.

        Shape:
            - Output: :math:`(C)`

              | where
              |
              | :math:`C` = number of classes
        """
        return self.class_distributions(subset=subset, processing=processing)[self._most_detailed_labeling_type]
