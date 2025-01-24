""" Utility methods for tree segmentation tasks. """

__all__ = ["get_tree_center"]

from typing import Dict, Literal

import numpy

from pointtorch import PointCloud


def get_tree_center(  # pylint: disable=too-many-locals
    instance_points: PointCloud,
    class_to_id: Dict[str, int],
    dataset: Literal["ForInstance", "TreeLearn"],
    target_z: float = 3,
    verticality_threshold: float = 0.6,
) -> numpy.ndarray:
    """
     Calculates the 3D position of a tree instance. The position is set to the position of the trunk at height
    code:`target_z` if there are trunk points at that target height. Otherwise the centroid of all tree points is used
    to calculate the to calculate the xy position. In case of the FOR-Instance dataset, the trunk points are identified
    based on the ground-truth semantic segmentation labels. In case of the TreeLearn dataset, the trunk points are
    identified based on the verticality feature computed during preprocessing.

    Args:
        instance_points: Points belonging to the tree instance for which to compute the position.
        class_to_id: Mapping from class names to numeric class IDs.
        dataset: Name of the dataset from which the tree instance was obtained: `"ForInstance"` | `"TreeLearn"`.
        target_z: Height at which to calculate the tree position.
        verticality_threshold: Maximum verticality of points to consider as non-trunk points in the `"TreeLearn"`
            dataset.

    Returns:
        3D tree position.

    Raises:
        ValueError: If :code:`instance_points` is empty.
    """

    if len(instance_points) == 0:
        raise ValueError("Encountered an empty instance.")

    if dataset == "ForInstance":
        trunk_class_id = class_to_id["Stem"]
        woody_branches_class_id = class_to_id["Woody branches"]
        live_branches_class_id = class_to_id["Live branches"]

        tree_points = instance_points[  # type: ignore[operator]
            (instance_points["classification"] == trunk_class_id)
            | (instance_points["classification"] == woody_branches_class_id)
            | (instance_points["classification"] == live_branches_class_id)
        ].xyz()
        trunk_points = instance_points[  # type: ignore[operator]
            instance_points["classification"] == trunk_class_id
        ].xyz()
    else:
        tree_class_id = class_to_id["Tree"]
        tree_points = instance_points[  # type: ignore[operator]
            instance_points["classification"] == tree_class_id
        ].xyz()
        mask_verticality = numpy.squeeze(tree_points["verticality"] > verticality_threshold)
        trunk_points = tree_points[mask_verticality]

    if len(tree_points[:, 2]) > 11:
        min_z = numpy.partition(tree_points[:, 2], 10)[10]
    else:
        min_z = tree_points[:, 2].min()

    z_thresh_lower = min_z + target_z - 0.25
    z_thresh_upper = min_z + target_z + 0.25
    mask_thresh_lower = trunk_points[:, 2] >= z_thresh_lower
    mask_thresh_upper = trunk_points[:, 2] <= z_thresh_upper

    trunk_points_of_interest = trunk_points[mask_thresh_lower & mask_thresh_upper]
    if len(trunk_points_of_interest) > 0:
        xy_position = numpy.mean(trunk_points_of_interest[:, :2], axis=0)
    if len(trunk_points) > 0:
        xy_position = numpy.mean(tree_points[:, :2], axis=0)
    else:
        xy_position = numpy.mean(tree_points[:, :2], axis=0)

    return numpy.array([*xy_position, min_z + target_z])
