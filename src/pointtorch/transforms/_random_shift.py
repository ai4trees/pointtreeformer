""" Random shifting of point clouds. """

__all__ = ["RandomShift"]

from typing import Optional

import numpy

from pointtorch import PointCloud


class RandomShift:  # pylint: disable=too-few-public-methods
    """
    Randomly shifts each coordinate dimension of a point cloud. The shifting factors are drawn from a normal
    distribution.

    Args:
        clip: Maximum magnitude of the random shifting factors from :code:`mean`. If set to :code:`None`, the magnitude
            of the shifting factors is not limited. Defaults to 2 m.
        generator: Numpy generator to be used for random number generation. Defaults to `None`, which means that the
            default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.
        scale: Standard deviation of the univariate Gaussian distribution used for sampling the shifting factors.
            Defaults to 0.05 m.
    """

    def __init__(
        self,
        clip: float = 2,
        generator: Optional[numpy.random.Generator] = None,
        inplace: bool = False,
        scale: float = 0.05,
    ):
        if generator is None:
            self._generator = numpy.random.default_rng()
        else:
            self._generator = generator

        self._clip = clip
        self._inplace = inplace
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

        shifts = self._generator.normal(scale=self._scale, size=(3,))
        if self._clip is not None:
            shifts = numpy.clip(shifts, -self._clip, self._clip)
        point_cloud[["x", "y", "z"]] += shifts

        return point_cloud
