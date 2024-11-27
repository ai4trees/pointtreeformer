""" Random scaling of point clouds. """

__all__ = ["RandomScale"]

from typing import Optional

import numpy

from pointtorch import PointCloud


class RandomScale:  # pylint: disable=too-few-public-methods
    """
    Randomly scales each coordinate dimension of a point cloud. The scaling factors are drawn from a normal
    distribution.

    Args:
        clip: Maximum difference of the random scaling factors from :code:`mean`. If set to :code:`None`, the magnitude
            of the scaling factors is not limited. Defaults to 2.
        generator: Numpy generator to be used for random number generation. Defaults to `None`, which means that the
            default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.
        mean: Mean of the univariate Gaussian distribution used for sampling the scaling factors. Defaults to `1`.
        scale: Standard deviation of the univariate Gaussian distribution used for sampling the scaling factors.
            Defaults to 0.05.
    """

    def __init__(
        self,
        *,
        clip: Optional[float] = 2,
        generator: Optional[numpy.random.Generator] = None,
        inplace: bool = False,
        mean: float = 1.0,
        scale: float = 0.05,
    ):

        if generator is None:
            self._generator = numpy.random.default_rng()
        else:
            self._generator = generator

        self._clip = clip
        self._inplace = inplace
        self._mean = mean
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

        scale_values = self._generator.normal(loc=self._mean, scale=self._scale, size=(3,))
        if self._clip is not None:
            scale_values = numpy.clip(scale_values, self._mean - self._clip, self._mean + self._clip)

        point_cloud[["x", "y", "z"]] = point_cloud.xyz() * scale_values

        return point_cloud
