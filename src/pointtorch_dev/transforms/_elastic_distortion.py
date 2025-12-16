"""Elastic distortion on point clouds."""

__all__ = ["ElasticDistortion"]

from typing import Optional

import numpy as np
from pointtorch import PointCloud
import scipy


class ElasticDistortion:  # pylint: disable=too-few-public-methods
    r"""
    Applies elastic distortion to a point cloud. Creates a grid of 3D offset vectors sampled from a standard gaussian
    distribution, smoothes them with an approximated Gaussian blur, and uses interpolation to get per-point offsets.
    This transformation may be used for data augmentation. The original implementation can be found at
    https://github.com/Pointcept/Pointcept.

    Args:
        grid_cell_size: Size of the grid cells. Smaller values lead to finer, larger values to coarser distortions.
            Defaults to :code:`0.5`.
        magnitude: Scale factor each per-point offset is multiplied with. Defaults to :code:`1.0`.
        num_smoothing_iterations: Number of iterations used to approximate a Gaussian blur with repeated box blurs.
            Defaults to :code:`2`.
        generator: Numpy generator to be used for random number generation. Defaults to `None`, which means that the
            default numpy random generator is used.
        inplace: Whether the transformation should be applied inplace or the point cloud should be copied before.
            Defaults to `False`.

    Raises:
        ValueError:
            | If :code:`num_smoothing_iterations` is negative.
            | If :code:`grid_cell_size` is smaller than or equal to `0`.
    """

    def __init__(
        self,
        *,
        grid_cell_size: float = 0.5,
        magnitude: float = 1.0,
        num_smoothing_iterations: int = 2,
        generator: Optional[np.random.Generator] = None,
        inplace: bool = False,
    ):
        if generator is None:
            self._generator = np.random.default_rng()
        else:
            self._generator = generator
        self._inplace = inplace

        if grid_cell_size <= 0:
            raise ValueError("Granularity must be larger than 0.")

        if num_smoothing_iterations < 0:
            raise ValueError("Number of smoothing iterations must be non-negative.")

        self._grid_cell_size = grid_cell_size
        self._magnitude = magnitude
        self._num_smoothing_iterations = num_smoothing_iterations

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

        max_xyz = point_cloud.xyz().max(axis=0)
        min_xyz = point_cloud.xyz().min(axis=0)
        xyz_ranges = max_xyz - min_xyz
        padding = 2

        noise_grid_dimensions = (xyz_ranges // self._grid_cell_size).astype(np.int64) + padding
        noise_grid = self._generator.standard_normal((*noise_grid_dimensions, 3), dtype=np.float32)

        # Approximate gaussian blur with per-axis repeated box blurs - computationally more efficient
        box_blur_x = np.ones((3, 1, 1, 1), dtype=np.float32) / 3.0
        box_blur_y = np.ones((1, 3, 1, 1), dtype=np.float32) / 3.0
        box_blur_z = np.ones((1, 1, 3, 1), dtype=np.float32) / 3.0

        for _ in range(self._num_smoothing_iterations):
            noise_grid = scipy.ndimage.convolve(noise_grid, box_blur_x, mode="constant", cval=0.0)
            noise_grid = scipy.ndimage.convolve(noise_grid, box_blur_y, mode="constant", cval=0.0)
            noise_grid = scipy.ndimage.convolve(noise_grid, box_blur_z, mode="constant", cval=0.0)

        noise_grid_points = [
            np.linspace(axis_start, axis_end, num=dimension)
            for axis_start, axis_end, dimension in zip(
                min_xyz - self._grid_cell_size,
                max_xyz + self._grid_cell_size,
                noise_grid_dimensions,
            )
        ]
        interpolator = scipy.interpolate.RegularGridInterpolator(
            noise_grid_points, noise_grid, bounds_error=False, fill_value=0.0
        )

        offsets = interpolator(point_cloud.xyz()) * self._magnitude
        point_cloud[["x", "y", "z"]] += offsets

        return point_cloud
