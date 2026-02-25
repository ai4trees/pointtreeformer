"""Utility methods for tree segmentation tasks."""

__all__ = ["get_tree_center"]

from typing import Dict, Optional, List, Literal

import numpy as np
import numpy.typing as npt

from pointtorch import PointCloud


def get_tree_center(  # pylint: disable=too-many-locals, too-many-branches
    instance_points: PointCloud,
    class_to_id: Dict[str, int],
    dataset: Literal[
        "Benchmarking", "Boreal3D", "ForInstanceV1", "ForInstanceV2", "ForestSemantic", "LAUTx", "TreeLearn"
    ],
    target_z: float = 3,
    verticality_threshold: float = 0.6,
) -> npt.NDArray:
    """
     Calculates the 3D position of a tree instance. The position is set to the position of the trunk at height
    code:`target_z` if there are trunk points at that target height. Otherwise the centroid of all tree points is used
    to calculate the to calculate the xy position. In case of the FOR-Instance dataset, the trunk points are identified
    based on the ground-truth semantic segmentation labels. In case of the TreeLearn dataset, the trunk points are
    identified based on the verticality feature computed during preprocessing.

    Args:
        instance_points: Points belonging to the tree instance for which to compute the position.
        class_to_id: Mapping from class names to numeric class IDs.
        dataset: Name of the dataset from which the tree instance was obtained.
        target_z: Height at which to calculate the tree position.
        verticality_threshold: Verticality threshold for identifying stem points if a dataset does not include a
            separate stem class. Verticality-based filtering is only applied if :code:`instance_points` includes a
            :code:`"verticality"` column.

    Returns:
        3D tree position.

    Raises:
        ValueError: If :code:`dataset` is set to an invalid value.
        ValueError: If :code:`instance_points` is empty.
    """

    if len(instance_points) == 0:
        raise ValueError("Encountered an empty instance.")

    filter_stem_points_by_verticality = "verticality" in instance_points

    stem_classes: Optional[List[str]] = None
    tree_classes: List[str] = []

    if dataset == "ForInstanceV1":
        stem_classes = ["Stem"]
        tree_classes = ["Stem", "Woody branches", "Live branches"]
        # since trunks are labeled exactly in the FOR-instance V1 dataset, no further filtering is needed
        filter_stem_points_by_verticality = False
    elif dataset in ["Boreal3d", "ForInstanceV2"]:
        stem_classes = ["Wood"]
        tree_classes = ["Wood", "Leaf"]
    elif dataset == "ForestSemantic":
        stem_classes = ["Trunk"]
        tree_classes = ["Trunk", "First-order branch", "Higher-order branch", "Foliage"]
        filter_stem_points_by_verticality = False
    elif dataset == "NibioMls":
        stem_classes = ["Stem"]
        tree_classes = ["Stem", "Vegetation"]
        filter_stem_points_by_verticality = False
    elif dataset in ["Benchmarking", "LAUTx", "TreeLearn"]:
        tree_classes = ["Tree"]
    else:
        raise ValueError(f"Invalid dataset: {dataset}")

    tree_points = instance_points[
        np.isin(instance_points["classification"].to_numpy(), [class_to_id[class_name] for class_name in tree_classes])
    ]

    if stem_classes is not None:
        stem_points = instance_points[
            np.isin(
                instance_points["classification"].to_numpy(), [class_to_id[class_name] for class_name in stem_classes]
            )
        ]
    else:
        stem_points = tree_points

    if filter_stem_points_by_verticality:
        mask_verticality = stem_points["verticality"] > verticality_threshold
        stem_points = stem_points[mask_verticality]

    tree_points_xyz = tree_points.xyz()  # type: ignore[operator]
    stem_points_xyz = stem_points.xyz()  # type: ignore[operator]

    if len(tree_points_xyz) >= 1000:
        min_z = np.partition(tree_points_xyz[:, 2], 10)[10]
    else:
        min_z = tree_points_xyz[:, 2].min()

    z_thresh_lower = min_z + target_z - 0.25
    z_thresh_upper = min_z + target_z + 0.25
    mask_thresh_lower = stem_points_xyz[:, 2] >= z_thresh_lower
    mask_thresh_upper = stem_points_xyz[:, 2] <= z_thresh_upper

    stem_points_of_interest = stem_points_xyz[mask_thresh_lower & mask_thresh_upper]
    if len(stem_points_of_interest) > 0:
        xy_position = np.mean(stem_points_of_interest[:, :2], axis=0)
    elif len(stem_points_xyz) > 0:
        xy_position = np.mean(stem_points_xyz[:, :2], axis=0)
    else:
        xy_position = np.mean(tree_points_xyz[:, :2], axis=0)

    return np.array([*xy_position, min_z + target_z])
