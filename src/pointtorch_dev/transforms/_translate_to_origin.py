"""Translation of point clouds to the coordinate origin."""

__all__ = ["TranslateToOrigin"]

from typing import Optional

import numpy as np

from pointtorch import PointCloud


class TranslateToOrigin:  # pylint: disable=too-few-public-methods
    """Translates a point cloud so that its center is located in the coordinate origin.

    Args:
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.
    """

    def __init__(self, inplace: bool = False) -> None:
        self._inplace = inplace

    def __call__(self, point_cloud: PointCloud, center: Optional[np.ndarray] = None) -> PointCloud:
        """
        Applies the transformation to a point cloud.

        Args:
            point_cloud: Point cloud to be transformed.
            center: Center of the point cloud. Defaults to `None`, which means that the centroid of all points in the
                point cloud is used as center point.

        Returns:
            PointCloud: Transformed point cloud.
        """

        if not self._inplace:
            point_cloud = point_cloud.copy()  # type: ignore[assignment]

        center = point_cloud.xyz().mean(axis=0)
        point_cloud[["x", "y", "z"]] = point_cloud.xyz() - center  # type: ignore[operator]

        return point_cloud
