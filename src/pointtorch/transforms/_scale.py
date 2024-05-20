""" Scaling of point clouds. """

__all__ = ["Scale"]

from typing import Union

import numpy

from pointtorch import PointCloud


class Scale:  # pylint: disable=too-few-public-methods
    r"""
    Scales the coordinate dimensions of a point cloud by the given scaling factor.

    Args:
        scale: Scaling factor. Can be either a scalar or an array with shape :math:`(3)`.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.

    Raises:
        ValueError: If :code:`scale` is an array with less or more than three elements.
    """

    def __init__(self, scale: Union[float, numpy.ndarray], inplace: bool = False):
        self._inplace = inplace

        if isinstance(scale, numpy.ndarray) and len(scale) != 3:
            raise ValueError(
                "The 'scale' parameter of the Scale transformation must be either a scalar value or an \
                             array with three elements."
            )

        self._scale = scale

    def __call__(self, point_cloud: PointCloud) -> PointCloud:
        """
        Applies the transformation to a point cloud.

        Args:
            point_cloud: Point cloud to be transformed.

        Returns:
            PointCloud: Transformed point cloud.
        """

        if not self._inplace:
            point_cloud = point_cloud.copy()  # type: ignore[assignment]

        point_cloud[["x", "y", "z"]] = point_cloud.xyz() * self._scale

        print("_scale", self._scale)
        print("point_cloud", point_cloud[["x", "y", "z"]])

        return point_cloud
