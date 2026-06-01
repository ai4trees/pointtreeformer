"""Boreal 3D data module."""

__all__ = ["Boreal3dDataModule"]

from pathlib import Path
from typing import cast, Dict, List, Literal, Optional, Union
import shutil

import numpy as np
from pointtorch.io import download_file, unzip

from ._point_cloud_data_module import PointCloudDataModule


class Boreal3dDataModule(PointCloudDataModule):
    """
    Data module representing the Boreal3D dataset described in the paper `Liu, Jing, et al. "Advancing the \
    Understanding of Fine-Grained 3D Forest Structures using Digital Cousins and Simulation-to-Reality: Methods and \
    Datasets." arXiv preprint arXiv:2501.03637 (2025). <https://doi.org/10.48550/arXiv.2501.03637>`__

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
        seed: Random seed to be used for data shuffling. Defaults to :code:`None`, which means that random processes are
            not seeded. Defaults to 42.
        val_size: Number or percentage of plots that should be used for validation. Defaults to 0.2.
        test_size: Number or percentage of plots that should be used for testing. Defaults to 0.2.
        platforms: List of the sensor platforms to include in the dataset: :code:`"TLS"` | :code:`"MLS"` | :code:`"ULS"`
            | :code:`"ALS"`. Defaults to :code:`None`, which means that all sensor platforms are included
        url: Url from which the dataset can be downloaded.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals
        self,
        unprocessed_dir: str,
        preprocessed_dir: str,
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
        seed: Optional[int] = 42,
        val_size: Union[float, int] = 0.2,
        test_size: Union[float, int] = 0.2,
        platforms: Optional[List[Literal["TLS", "MLS", "ULS", "ALS"]]] = None,
        url: str = "https://drive.usercontent.google.com/download?id=11nioDLNZMRI-Jp7df8IrI0sED31RIjp8&export="
        "download&confirm=t&uuid=082b6482-3ed1-4ceb-9962-e9d8717e4366",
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
        self._seed = seed
        self._val_size = val_size
        self._test_size = test_size
        self._platforms = platforms if platforms is not None else ["TLS", "MLS", "ULS", "ALS"]
        self._url = url

        self._split: Dict[str, List[str]] = {}

        self.preprocess()

    def _unprocessed_class_map(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of numeric class IDs to class names for the unprocessed files.
        """

        return {
            0: "Understory",
            1: "Terrain",
            2: "Leaf",
            3: "Wood",
        }

    def _unprocessed_classes_with_instance_labels(self) -> Dict[str, List[str]]:
        """
        Returns:
            A dictionary defining the semantic classes for which instance labels are available. They keys of the
            dictionary are the class names, which either can be the name of an existing semantic classes of the dataset
            or a newly introduced name for a class that results from the aggregation of several semantic classes. The
            values of the dictionary are lists of semantic class names that form the aggregated classes.
        """

        return {"Tree": ["Leaf", "Wood"]}

    def _unprocessed_semantic_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the semantic segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "semantic_id"

    def _unprocessed_instance_segmentation_target_column(self) -> Optional[str]:
        """
        Returns:
            Name of the point cloud column containing the instance segmentation labels in the unprocessed point cloud
            files, or :code:`None` if no such labels are available.
        """

        return "instance_id"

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

        return None

    def _file_sizes(self) -> Dict[str, int]:
        """
        Returns:
            Dictionary mapping file paths to the expected file size.
        """

        return {
            "EasyPlot1/ALS.laz": 23334,
            "EasyPlot1/MLS.laz": 58322124,
            "EasyPlot1/TLS.laz": 66078517,
            "EasyPlot1/ULS.laz": 2036308,
            "EasyPlot10/ALS.laz": 26712,
            "EasyPlot10/MLS.laz": 57519988,
            "EasyPlot10/TLS.laz": 63467673,
            "EasyPlot10/ULS.laz": 2370929,
            "EasyPlot11/ALS.laz": 21838,
            "EasyPlot11/MLS.laz": 53841415,
            "EasyPlot11/TLS.laz": 53826702,
            "EasyPlot11/ULS.laz": 1898335,
            "EasyPlot12/ALS.laz": 23284,
            "EasyPlot12/MLS.laz": 53897759,
            "EasyPlot12/TLS.laz": 55937511,
            "EasyPlot12/ULS.laz": 1961654,
            "EasyPlot13/ALS.laz": 23755,
            "EasyPlot13/MLS.laz": 57425571,
            "EasyPlot13/TLS.laz": 57125656,
            "EasyPlot13/ULS.laz": 1932596,
            "EasyPlot14/ALS.laz": 25587,
            "EasyPlot14/MLS.laz": 58003811,
            "EasyPlot14/TLS.laz": 60487151,
            "EasyPlot14/ULS.laz": 2121739,
            "EasyPlot15/ALS.laz": 24069,
            "EasyPlot15/MLS.laz": 55164212,
            "EasyPlot15/TLS.laz": 57952751,
            "EasyPlot15/ULS.laz": 2008382,
            "EasyPlot16/ALS.laz": 24155,
            "EasyPlot16/MLS.laz": 57215151,
            "EasyPlot16/TLS.laz": 59057194,
            "EasyPlot16/ULS.laz": 1991368,
            "EasyPlot17/ALS.laz": 20442,
            "EasyPlot17/MLS.laz": 43966057,
            "EasyPlot17/TLS.laz": 48905620,
            "EasyPlot17/ULS.laz": 1796967,
            "EasyPlot18/ALS.laz": 21932,
            "EasyPlot18/MLS.laz": 56190571,
            "EasyPlot18/TLS.laz": 62509507,
            "EasyPlot18/ULS.laz": 1803357,
            "EasyPlot19/ALS.laz": 24264,
            "EasyPlot19/MLS.laz": 51666709,
            "EasyPlot19/TLS.laz": 62724008,
            "EasyPlot19/ULS.laz": 1952090,
            "EasyPlot2/ALS.laz": 20770,
            "EasyPlot2/MLS.laz": 51677386,
            "EasyPlot2/TLS.laz": 60019475,
            "EasyPlot2/ULS.laz": 1844056,
            "EasyPlot20/ALS.laz": 23856,
            "EasyPlot20/MLS.laz": 55790223,
            "EasyPlot20/TLS.laz": 63016931,
            "EasyPlot20/ULS.laz": 2022821,
            "EasyPlot21/ALS.laz": 22932,
            "EasyPlot21/MLS.laz": 56817987,
            "EasyPlot21/TLS.laz": 64876257,
            "EasyPlot21/ULS.laz": 1938608,
            "EasyPlot22/ALS.laz": 23974,
            "EasyPlot22/MLS.laz": 52576981,
            "EasyPlot22/TLS.laz": 55556110,
            "EasyPlot22/ULS.laz": 1965427,
            "EasyPlot23/ALS.laz": 22934,
            "EasyPlot23/MLS.laz": 54530267,
            "EasyPlot23/TLS.laz": 59319393,
            "EasyPlot23/ULS.laz": 1916966,
            "EasyPlot24/ALS.laz": 21416,
            "EasyPlot24/MLS.laz": 45895591,
            "EasyPlot24/TLS.laz": 53076834,
            "EasyPlot24/ULS.laz": 1892917,
            "EasyPlot25/ALS.laz": 22959,
            "EasyPlot25/MLS.laz": 49437669,
            "EasyPlot25/TLS.laz": 52600673,
            "EasyPlot25/ULS.laz": 1874278,
            "EasyPlot26/ALS.laz": 25903,
            "EasyPlot26/MLS.laz": 51413415,
            "EasyPlot26/TLS.laz": 59642410,
            "EasyPlot26/ULS.laz": 2340466,
            "EasyPlot27/ALS.laz": 23811,
            "EasyPlot27/MLS.laz": 54371786,
            "EasyPlot27/TLS.laz": 57253868,
            "EasyPlot27/ULS.laz": 1898026,
            "EasyPlot28/ALS.laz": 22759,
            "EasyPlot28/MLS.laz": 41091057,
            "EasyPlot28/TLS.laz": 43119834,
            "EasyPlot28/ULS.laz": 1835912,
            "EasyPlot29/ALS.laz": 23701,
            "EasyPlot29/MLS.laz": 57229977,
            "EasyPlot29/TLS.laz": 61700644,
            "EasyPlot29/ULS.laz": 2019279,
            "EasyPlot3/ALS.laz": 26214,
            "EasyPlot3/MLS.laz": 56334136,
            "EasyPlot3/TLS.laz": 58142999,
            "EasyPlot3/ULS.laz": 2208904,
            "EasyPlot30/ALS.laz": 23325,
            "EasyPlot30/MLS.laz": 56911319,
            "EasyPlot30/TLS.laz": 58798034,
            "EasyPlot30/ULS.laz": 1926761,
            "EasyPlot31/ALS.laz": 26401,
            "EasyPlot31/MLS.laz": 58643301,
            "EasyPlot31/TLS.laz": 64208893,
            "EasyPlot31/ULS.laz": 2352515,
            "EasyPlot32/ALS.laz": 23510,
            "EasyPlot32/MLS.laz": 56819366,
            "EasyPlot32/TLS.laz": 65342929,
            "EasyPlot32/ULS.laz": 1919776,
            "EasyPlot33/ALS.laz": 26633,
            "EasyPlot33/MLS.laz": 62981924,
            "EasyPlot33/TLS.laz": 60089521,
            "EasyPlot33/ULS.laz": 2101886,
            "EasyPlot34/ALS.laz": 22552,
            "EasyPlot34/MLS.laz": 60284175,
            "EasyPlot34/TLS.laz": 62374825,
            "EasyPlot34/ULS.laz": 1897236,
            "EasyPlot4/ALS.laz": 19741,
            "EasyPlot4/MLS.laz": 48381876,
            "EasyPlot4/TLS.laz": 55544334,
            "EasyPlot4/ULS.laz": 1655128,
            "EasyPlot5/ALS.laz": 24024,
            "EasyPlot5/MLS.laz": 52912243,
            "EasyPlot5/TLS.laz": 61594278,
            "EasyPlot5/ULS.laz": 2073303,
            "EasyPlot6/ALS.laz": 21088,
            "EasyPlot6/MLS.laz": 47363710,
            "EasyPlot6/TLS.laz": 56223153,
            "EasyPlot6/ULS.laz": 1794715,
            "EasyPlot7/ALS.laz": 25406,
            "EasyPlot7/MLS.laz": 54927551,
            "EasyPlot7/TLS.laz": 61214505,
            "EasyPlot7/ULS.laz": 2149027,
            "EasyPlot8/ALS.laz": 25154,
            "EasyPlot8/MLS.laz": 53642486,
            "EasyPlot8/TLS.laz": 57394896,
            "EasyPlot8/ULS.laz": 2182697,
            "EasyPlot9/ALS.laz": 19570,
            "EasyPlot9/MLS.laz": 39320586,
            "EasyPlot9/TLS.laz": 47195153,
            "EasyPlot9/ULS.laz": 1720511,
            "MediumPlot1/ALS.laz": 27546,
            "MediumPlot1/MLS.laz": 67679740,
            "MediumPlot1/TLS.laz": 65987276,
            "MediumPlot1/ULS.laz": 2237752,
            "MediumPlot10/ALS.laz": 29381,
            "MediumPlot10/MLS.laz": 71846247,
            "MediumPlot10/TLS.laz": 64477497,
            "MediumPlot10/ULS.laz": 2398017,
            "MediumPlot11/ALS.laz": 28468,
            "MediumPlot11/MLS.laz": 68179589,
            "MediumPlot11/TLS.laz": 66897729,
            "MediumPlot11/ULS.laz": 2468348,
            "MediumPlot12/ALS.laz": 31257,
            "MediumPlot12/MLS.laz": 70685482,
            "MediumPlot12/TLS.laz": 70685216,
            "MediumPlot12/ULS.laz": 2622375,
            "MediumPlot13/ALS.laz": 29303,
            "MediumPlot13/MLS.laz": 65643973,
            "MediumPlot13/TLS.laz": 63107526,
            "MediumPlot13/ULS.laz": 2569639,
            "MediumPlot14/ALS.laz": 27917,
            "MediumPlot14/MLS.laz": 66897930,
            "MediumPlot14/TLS.laz": 69571233,
            "MediumPlot14/ULS.laz": 2329343,
            "MediumPlot15/ALS.laz": 31392,
            "MediumPlot15/MLS.laz": 69984864,
            "MediumPlot15/TLS.laz": 68662159,
            "MediumPlot15/ULS.laz": 2611331,
            "MediumPlot16/ALS.laz": 30566,
            "MediumPlot16/MLS.laz": 63429426,
            "MediumPlot16/TLS.laz": 64484858,
            "MediumPlot16/ULS.laz": 2514765,
            "MediumPlot17/ALS.laz": 26007,
            "MediumPlot17/MLS.laz": 64142917,
            "MediumPlot17/TLS.laz": 65462291,
            "MediumPlot17/ULS.laz": 2075019,
            "MediumPlot18/ALS.laz": 30161,
            "MediumPlot18/MLS.laz": 67488779,
            "MediumPlot18/TLS.laz": 63082140,
            "MediumPlot18/ULS.laz": 2495534,
            "MediumPlot19/ALS.laz": 28668,
            "MediumPlot19/MLS.laz": 63573023,
            "MediumPlot19/TLS.laz": 72308932,
            "MediumPlot19/ULS.laz": 2360583,
            "MediumPlot2/ALS.laz": 26346,
            "MediumPlot2/MLS.laz": 67699801,
            "MediumPlot2/TLS.laz": 65339743,
            "MediumPlot2/ULS.laz": 2155744,
            "MediumPlot20/ALS.laz": 27316,
            "MediumPlot20/MLS.laz": 61400154,
            "MediumPlot20/TLS.laz": 70845703,
            "MediumPlot20/ULS.laz": 2315591,
            "MediumPlot21/ALS.laz": 26929,
            "MediumPlot21/MLS.laz": 56869103,
            "MediumPlot21/TLS.laz": 57906127,
            "MediumPlot21/ULS.laz": 2308664,
            "MediumPlot22/ALS.laz": 28358,
            "MediumPlot22/MLS.laz": 68529995,
            "MediumPlot22/TLS.laz": 70146592,
            "MediumPlot22/ULS.laz": 2256541,
            "MediumPlot23/ALS.laz": 29198,
            "MediumPlot23/MLS.laz": 68601082,
            "MediumPlot23/TLS.laz": 62469907,
            "MediumPlot23/ULS.laz": 2446265,
            "MediumPlot24/ALS.laz": 28503,
            "MediumPlot24/MLS.laz": 69444191,
            "MediumPlot24/TLS.laz": 63734274,
            "MediumPlot24/ULS.laz": 2486581,
            "MediumPlot25/ALS.laz": 28639,
            "MediumPlot25/MLS.laz": 64284105,
            "MediumPlot25/TLS.laz": 68875421,
            "MediumPlot25/ULS.laz": 2369587,
            "MediumPlot26/ALS.laz": 28248,
            "MediumPlot26/MLS.laz": 67200961,
            "MediumPlot26/TLS.laz": 69232204,
            "MediumPlot26/ULS.laz": 2255227,
            "MediumPlot27/ALS.laz": 25850,
            "MediumPlot27/MLS.laz": 65845675,
            "MediumPlot27/TLS.laz": 61268529,
            "MediumPlot27/ULS.laz": 2290955,
            "MediumPlot28/ALS.laz": 29354,
            "MediumPlot28/MLS.laz": 70405480,
            "MediumPlot28/TLS.laz": 62906785,
            "MediumPlot28/ULS.laz": 2511160,
            "MediumPlot29/ALS.laz": 28902,
            "MediumPlot29/MLS.laz": 62718782,
            "MediumPlot29/TLS.laz": 68534707,
            "MediumPlot29/ULS.laz": 2338858,
            "MediumPlot3/ALS.laz": 28772,
            "MediumPlot3/MLS.laz": 67102611,
            "MediumPlot3/TLS.laz": 60871751,
            "MediumPlot3/ULS.laz": 2721488,
            "MediumPlot30/ALS.laz": 27908,
            "MediumPlot30/MLS.laz": 64669611,
            "MediumPlot30/TLS.laz": 66717657,
            "MediumPlot30/ULS.laz": 2264061,
            "MediumPlot31/ALS.laz": 27565,
            "MediumPlot31/MLS.laz": 75206629,
            "MediumPlot31/TLS.laz": 66370768,
            "MediumPlot31/ULS.laz": 2249916,
            "MediumPlot32/ALS.laz": 31219,
            "MediumPlot32/MLS.laz": 68790145,
            "MediumPlot32/TLS.laz": 73604591,
            "MediumPlot32/ULS.laz": 2669778,
            "MediumPlot33/ALS.laz": 27578,
            "MediumPlot33/MLS.laz": 56102679,
            "MediumPlot33/TLS.laz": 53550648,
            "MediumPlot33/ULS.laz": 2262162,
            "MediumPlot4/ALS.laz": 27190,
            "MediumPlot4/MLS.laz": 67176695,
            "MediumPlot4/TLS.laz": 71424960,
            "MediumPlot4/ULS.laz": 2322387,
            "MediumPlot5/ALS.laz": 28541,
            "MediumPlot5/MLS.laz": 60167303,
            "MediumPlot5/TLS.laz": 70624654,
            "MediumPlot5/ULS.laz": 2421857,
            "MediumPlot6/ALS.laz": 29981,
            "MediumPlot6/MLS.laz": 71182392,
            "MediumPlot6/TLS.laz": 67143487,
            "MediumPlot6/ULS.laz": 2483107,
            "MediumPlot7/ALS.laz": 30973,
            "MediumPlot7/MLS.laz": 63565065,
            "MediumPlot7/TLS.laz": 70282972,
            "MediumPlot7/ULS.laz": 2589432,
            "MediumPlot8/ALS.laz": 28351,
            "MediumPlot8/MLS.laz": 70148856,
            "MediumPlot8/TLS.laz": 62985049,
            "MediumPlot8/ULS.laz": 2363532,
            "MediumPlot9/ALS.laz": 30158,
            "MediumPlot9/MLS.laz": 63750381,
            "MediumPlot9/TLS.laz": 72763824,
            "MediumPlot9/ULS.laz": 2766128,
            "TwoLayerPlot1/ALS.laz": 32686,
            "TwoLayerPlot1/MLS.laz": 77403704,
            "TwoLayerPlot1/TLS.laz": 72941482,
            "TwoLayerPlot1/ULS.laz": 2663608,
            "TwoLayerPlot10/ALS.laz": 30366,
            "TwoLayerPlot10/MLS.laz": 66706125,
            "TwoLayerPlot10/TLS.laz": 72823051,
            "TwoLayerPlot10/ULS.laz": 2179313,
            "TwoLayerPlot11/ALS.laz": 32729,
            "TwoLayerPlot11/MLS.laz": 76884990,
            "TwoLayerPlot11/TLS.laz": 76066488,
            "TwoLayerPlot11/ULS.laz": 2561519,
            "TwoLayerPlot12/ALS.laz": 33011,
            "TwoLayerPlot12/MLS.laz": 72864465,
            "TwoLayerPlot12/TLS.laz": 67261231,
            "TwoLayerPlot12/ULS.laz": 2540492,
            "TwoLayerPlot13/ALS.laz": 33482,
            "TwoLayerPlot13/MLS.laz": 77139875,
            "TwoLayerPlot13/TLS.laz": 75411465,
            "TwoLayerPlot13/ULS.laz": 2515362,
            "TwoLayerPlot14/ALS.laz": 33022,
            "TwoLayerPlot14/MLS.laz": 71541157,
            "TwoLayerPlot14/TLS.laz": 70929594,
            "TwoLayerPlot14/ULS.laz": 2537413,
            "TwoLayerPlot15/ALS.laz": 31446,
            "TwoLayerPlot15/MLS.laz": 76470675,
            "TwoLayerPlot15/TLS.laz": 74728032,
            "TwoLayerPlot15/ULS.laz": 2442082,
            "TwoLayerPlot16/ALS.laz": 33618,
            "TwoLayerPlot16/MLS.laz": 82294815,
            "TwoLayerPlot16/TLS.laz": 72706076,
            "TwoLayerPlot16/ULS.laz": 2763304,
            "TwoLayerPlot17/ALS.laz": 31010,
            "TwoLayerPlot17/MLS.laz": 78967712,
            "TwoLayerPlot17/TLS.laz": 70878543,
            "TwoLayerPlot17/ULS.laz": 2285397,
            "TwoLayerPlot18/ALS.laz": 31455,
            "TwoLayerPlot18/MLS.laz": 75517460,
            "TwoLayerPlot18/TLS.laz": 66749823,
            "TwoLayerPlot18/ULS.laz": 2398937,
            "TwoLayerPlot19/ALS.laz": 35259,
            "TwoLayerPlot19/MLS.laz": 80195852,
            "TwoLayerPlot19/TLS.laz": 79127122,
            "TwoLayerPlot19/ULS.laz": 2907185,
            "TwoLayerPlot2/ALS.laz": 31301,
            "TwoLayerPlot2/MLS.laz": 77078383,
            "TwoLayerPlot2/TLS.laz": 74039401,
            "TwoLayerPlot2/ULS.laz": 2516330,
            "TwoLayerPlot20/ALS.laz": 31353,
            "TwoLayerPlot20/MLS.laz": 72179452,
            "TwoLayerPlot20/TLS.laz": 67891819,
            "TwoLayerPlot20/ULS.laz": 2676307,
            "TwoLayerPlot21/ALS.laz": 32325,
            "TwoLayerPlot21/MLS.laz": 73692027,
            "TwoLayerPlot21/TLS.laz": 70062967,
            "TwoLayerPlot21/ULS.laz": 2540618,
            "TwoLayerPlot22/ALS.laz": 35552,
            "TwoLayerPlot22/MLS.laz": 74927541,
            "TwoLayerPlot22/TLS.laz": 76345126,
            "TwoLayerPlot22/ULS.laz": 2884143,
            "TwoLayerPlot23/ALS.laz": 31058,
            "TwoLayerPlot23/MLS.laz": 75546425,
            "TwoLayerPlot23/TLS.laz": 66018739,
            "TwoLayerPlot23/ULS.laz": 2409444,
            "TwoLayerPlot24/ALS.laz": 33225,
            "TwoLayerPlot24/MLS.laz": 77890761,
            "TwoLayerPlot24/TLS.laz": 65555658,
            "TwoLayerPlot24/ULS.laz": 2687023,
            "TwoLayerPlot25/ALS.laz": 33420,
            "TwoLayerPlot25/MLS.laz": 60721877,
            "TwoLayerPlot25/TLS.laz": 76120693,
            "TwoLayerPlot25/ULS.laz": 2562493,
            "TwoLayerPlot26/ALS.laz": 31927,
            "TwoLayerPlot26/MLS.laz": 76787996,
            "TwoLayerPlot26/TLS.laz": 70106661,
            "TwoLayerPlot26/ULS.laz": 2130376,
            "TwoLayerPlot27/ALS.laz": 32899,
            "TwoLayerPlot27/MLS.laz": 76087218,
            "TwoLayerPlot27/TLS.laz": 71354165,
            "TwoLayerPlot27/ULS.laz": 2773845,
            "TwoLayerPlot28/ALS.laz": 33297,
            "TwoLayerPlot28/MLS.laz": 83360221,
            "TwoLayerPlot28/TLS.laz": 73023265,
            "TwoLayerPlot28/ULS.laz": 2387728,
            "TwoLayerPlot29/ALS.laz": 33974,
            "TwoLayerPlot29/MLS.laz": 76815453,
            "TwoLayerPlot29/TLS.laz": 72575141,
            "TwoLayerPlot29/ULS.laz": 2758586,
            "TwoLayerPlot3/ALS.laz": 32583,
            "TwoLayerPlot3/MLS.laz": 66185621,
            "TwoLayerPlot3/TLS.laz": 70874729,
            "TwoLayerPlot3/ULS.laz": 2690918,
            "TwoLayerPlot30/ALS.laz": 31410,
            "TwoLayerPlot30/MLS.laz": 77195638,
            "TwoLayerPlot30/TLS.laz": 75568639,
            "TwoLayerPlot30/ULS.laz": 2365690,
            "TwoLayerPlot31/ALS.laz": 31552,
            "TwoLayerPlot31/MLS.laz": 76288449,
            "TwoLayerPlot31/TLS.laz": 70450555,
            "TwoLayerPlot31/ULS.laz": 2441160,
            "TwoLayerPlot32/ALS.laz": 32941,
            "TwoLayerPlot32/MLS.laz": 78183521,
            "TwoLayerPlot32/TLS.laz": 70354627,
            "TwoLayerPlot32/ULS.laz": 2807528,
            "TwoLayerPlot33/ALS.laz": 32172,
            "TwoLayerPlot33/MLS.laz": 78382103,
            "TwoLayerPlot33/TLS.laz": 74008257,
            "TwoLayerPlot33/ULS.laz": 2432396,
            "TwoLayerPlot4/ALS.laz": 32505,
            "TwoLayerPlot4/MLS.laz": 77144170,
            "TwoLayerPlot4/TLS.laz": 70990840,
            "TwoLayerPlot4/ULS.laz": 2593201,
            "TwoLayerPlot5/ALS.laz": 33720,
            "TwoLayerPlot5/MLS.laz": 56180538,
            "TwoLayerPlot5/TLS.laz": 63799692,
            "TwoLayerPlot5/ULS.laz": 2885077,
            "TwoLayerPlot6/ALS.laz": 33955,
            "TwoLayerPlot6/MLS.laz": 80712942,
            "TwoLayerPlot6/TLS.laz": 77922241,
            "TwoLayerPlot6/ULS.laz": 2731815,
            "TwoLayerPlot7/ALS.laz": 32487,
            "TwoLayerPlot7/MLS.laz": 70901210,
            "TwoLayerPlot7/TLS.laz": 66084854,
            "TwoLayerPlot7/ULS.laz": 2693766,
            "TwoLayerPlot8/ALS.laz": 33615,
            "TwoLayerPlot8/MLS.laz": 77477119,
            "TwoLayerPlot8/TLS.laz": 73890055,
            "TwoLayerPlot8/ULS.laz": 2875586,
            "TwoLayerPlot9/ALS.laz": 30716,
            "TwoLayerPlot9/MLS.laz": 71442268,
            "TwoLayerPlot9/TLS.laz": 74593036,
            "TwoLayerPlot9/ULS.laz": 2355232,
        }

    def _split_data(self) -> None:
        """
        Splits the dataset into training, validation, and test data.
        """

        files = np.unique([file_id.split("/", maxsplit=1)[0] for file_id in self._file_sizes()])

        if isinstance(self._val_size, float):
            val_size = max(int(len(files) * self._val_size), 1)
        else:
            val_size = self._val_size

        if isinstance(self._test_size, float):
            test_size = max(int(len(files) * self._test_size), 1)
        else:
            test_size = self._test_size

        train_size = len(files) - val_size - test_size

        if train_size < 1:
            raise ValueError("Validation and test size are too large, training set size would be empty.")

        train_files = cast(List[str], list(np.random.choice(files, size=train_size, replace=False)))
        val_test_files = np.setdiff1d(files, train_files)

        val_files = cast(List[str], list(np.random.choice(val_test_files, size=val_size, replace=False)))
        test_files = cast(List[str], list(np.setdiff1d(val_test_files, val_files)))

        self._split = {"train": train_files, "val": val_files, "test": test_files}

    def _prepare_dataset(self) -> None:
        """
        Downloads the dataset and splits into training, validation, and test subsets.
        """

        if not self.is_downloaded():
            self._download()
        self._split_data()

    def _download(self) -> None:
        """
        Downloads and unzips the dataset.

        Raises:
            RuntimeError: If downloading or unzipping the downloaded files fails.
        """

        name = self.__class__.__name__.removesuffix("DataModule")
        zip_file_path = self._unprocessed_dir / "Boreal3D.zip"
        download_file(self._url, zip_file_path, progress_bar_desc=f"Download {name} dataset")
        unzip(zip_file_path, self._unprocessed_dir, progress_bar_desc=f"Extract {name} dataset")
        zip_file_path.unlink()
        for folder in (self._unprocessed_dir / "Boreal3D").iterdir():
            shutil.move(
                folder,
                self._unprocessed_dir / folder.relative_to(self._unprocessed_dir / "Boreal3D"),
            )
        shutil.rmtree(self._unprocessed_dir / "Boreal3D")

    def _unprocessed_train_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for training.
        """
        file_paths = []

        for platform in self._platforms:
            for file in self._split["train"]:
                file_paths.append((self._unprocessed_dir / file / platform).with_suffix(".laz"))
        return file_paths

    def _unprocessed_val_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for validation.
        """

        file_paths = []

        for platform in self._platforms:
            for file in self._split["val"]:
                file_paths.append((self._unprocessed_dir / file / platform).with_suffix(".laz"))
        return file_paths

    def _unprocessed_test_file_paths(self) -> List[Path]:
        """
        Returns:
            File paths of the unprocessed point cloud files to be used for testing.
        """

        file_paths = []

        for platform in self._platforms:
            for file in self._split["test"]:
                file_paths.append((self._unprocessed_dir / file / platform).with_suffix(".laz"))
        return file_paths
