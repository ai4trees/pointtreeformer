"""Random rotation of point clouds."""

__all__ = ["RandomRotate"]

from typing import Literal, Optional, Tuple

import numpy as np
from pointtorch import PointCloud


class RandomRotate:  # pylint: disable=too-few-public-methods
    r"""Rotates a point cloud about the given axis by an angle uniformly sampled from a given interval. This
    transformation may be used for data augmentation.

    Args:
        generator: Numpy generator to be used for random number generation. Defaults to `None`, which means that the
            default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.
        axis: Axis to rotate the point cloud about. Defaults to :code:`"z"`.
        angle_interval: Interval the rotation angle is sampled from. Defaults to :math:`(0, 2\pi)`.
    """

    def __init__(
        self,
        generator: Optional[np.random.Generator] = None,
        inplace: bool = False,
        *,
        axis: Literal["x", "y", "z"] = "z",
        angle_interval: Tuple[float, float] = (0, 2 * np.pi),
    ):
        if generator is None:
            self.generator = np.random.default_rng()
        else:
            self.generator = generator
        self._inplace = inplace

        self._axis = axis
        self._angle_interval = angle_interval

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

        rotation_angle = self.generator.uniform(self._angle_interval[0], self._angle_interval[1])

        if self._axis == "x":
            rotation_matrix = np.array(
                [
                    [1, 0, 0],
                    [0, np.cos(rotation_angle), -np.sin(rotation_angle)],
                    [0, np.sin(rotation_angle), np.cos(rotation_angle)],
                ]
            )
        elif self._axis == "y":
            rotation_matrix = np.array(
                [
                    [np.cos(rotation_angle), 0, np.sin(rotation_angle)],
                    [0, 1, 0],
                    [-np.sin(rotation_angle), 0, np.cos(rotation_angle)],
                ]
            )
        else:
            rotation_matrix = np.array(
                [
                    [np.cos(rotation_angle), -np.sin(rotation_angle), 0],
                    [np.sin(rotation_angle), np.cos(rotation_angle), 0],
                    [0, 0, 1],
                ]
            )

        point_cloud[["x", "y", "z"]] = np.matmul(rotation_matrix, point_cloud.xyz().T).T

        return point_cloud
