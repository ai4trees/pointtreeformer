""" Random rotation of point clouds. """

__all__ = ["RandomRotate"]

from typing import Optional

import numpy

from pointtorch import PointCloud


class RandomRotate:  # pylint: disable=too-few-public-methods
    r"""Rotates a point cloud about the z-axis by an angle uniformly sampled from :math:`[0, 2\pi]`. This transformation
    may be used for data augmentation.

    Args:
        generator: Numpy generator to be used for random number generation. Defaults to `None`, which means that the
            default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.
    """

    def __init__(self, generator: Optional[numpy.random.Generator] = None, inplace: bool = False):
        if generator is None:
            self._generator = numpy.random.default_rng()
        else:
            self._generator = generator
        self._inplace = inplace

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

        rotation_angle = numpy.random.uniform(0, 2 * numpy.pi)
        rotation_matrix = numpy.array(
            [
                [numpy.cos(rotation_angle), -numpy.sin(rotation_angle), 0],
                [numpy.sin(rotation_angle), numpy.cos(rotation_angle), 0],
                [0, 0, 1],
            ]
        )

        point_cloud[["x", "y", "z"]] = numpy.matmul(rotation_matrix, point_cloud.xyz().T).T

        return point_cloud
