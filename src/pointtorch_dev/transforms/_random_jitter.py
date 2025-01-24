""" Random jittering of point positions. """

__all__ = ["RandomJitter"]

from typing import Optional

import numpy

from pointtorch import PointCloud


class RandomJitter:  # pylint: disable=too-few-public-methods
    """Random jittering of point positions, i.e., random offsets drawn from a normal distribution are added to the
    coordinates of each point. This transformation may be used for data augmentation.

    Args:
        clip: Maximum difference of the random offset values from :code:`mean`. If set to :code:`None`, the magnitude of
            the offsets is not limited. Defaults to 0.05 m.
        generator: Numpy generator to be used for random number generation. Defaults to `None`, which means that the
            default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.
        mean: Mean of the univariate Gaussian distribution used for sampling the components of the offset vectors.
            Defaults to `0`.
        scale: Standard deviation of the univariate Gaussian distribution used for sampling the components of the offset
            vectors. Defaults to 0.01 m.

    Raises:
        ValueError: If :code:`clip` or :code:`mean` or :code:`scale` are set to negative values.
    """

    def __init__(
        self,
        *,
        clip: Optional[float] = 0.05,
        generator: Optional[numpy.random.Generator] = None,
        inplace: bool = False,
        mean: float = 0.0,
        scale: float = 0.01,
    ) -> None:
        super().__init__()
        if clip is not None and clip < 0:
            raise ValueError("The parameter 'clip' of the RandomJitter transform must not be negative.")
        if mean < 0:
            raise ValueError("The parameter 'inplace' of the RandomJitter transform must not be negative.")
        if scale < 0:
            raise ValueError("The parameter 'scale' of the RandomJitter transform must not be negative.")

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

        jitter_values = numpy.random.normal(loc=self._mean, scale=self._scale, size=(len(point_cloud), 3))
        if self._clip is not None:
            jitter_values = numpy.clip(jitter_values, self._mean - self._clip, self._mean + self._clip)

        point_cloud[["x", "y", "z"]] += jitter_values

        return point_cloud
