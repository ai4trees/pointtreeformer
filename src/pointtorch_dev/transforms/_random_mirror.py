"""Random mirroring of point clouds."""

__all__ = ["RandomMirror"]

from typing import List, Optional

import numpy as np
from pointtorch import PointCloud


class RandomMirror:  # pylint: disable=too-few-public-methods
    r"""Mirrors a point cloud on the given axes. Randomly decides whether to mirror on each axis using a given mirror
    probability. This transformation may be used for data augmentation.

    Args:
        axes: The axes the point cloud is potentially mirrored on. Defaults to :code:`["x", "y", "z"]`
        mirror_probability: The per-axis probability that the point cloud gets mirrored along the corresponding axis.
            Defaults to :code:`0.5`.
        generator: Numpy generator to be used for random number generation. Defaults to `None`, which means that the
            default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.

    Raises:
        ValueError:
            | If :code:`mirror_probability` is smaller than `0` or larger than `1`.
    """

    def __init__(
        self,
        *,
        axes: Optional[List[str]] = None,
        mirror_probability: float = 0.5,
        generator: Optional[np.random.Generator] = None,
        inplace: bool = False,
    ):
        if generator is None:
            self._generator = np.random.default_rng()
        else:
            self._generator = generator
        self._inplace = inplace

        if mirror_probability < 0 or mirror_probability > 1:
            raise ValueError("Mirror probability must be between 0 and 1.")

        self._mirror_probability = mirror_probability
        self._axes = np.array(axes) or np.array(["x", "y", "z"])

    def __call__(self, point_cloud: PointCloud) -> PointCloud:
        """
        Applies the transformation to a point cloud.

        Args:
            point_cloud: Point cloud to be transformed.

        Returns:
            The transformed point cloud.
        """

        if not self._inplace:
            point_cloud = point_cloud.copy()  # type: ignore[assignment]

        mirror_decisions = self._generator.binomial(n=1, p=self._mirror_probability, size=len(self._axes))
        mirror_axes = self._axes[np.where(mirror_decisions == 1)[0]]

        point_cloud[mirror_axes] = -point_cloud[mirror_axes]

        return point_cloud
