"""PyTorch sampler with the objective of sampling points with good spatial coverage, optionally further influenced
by per-point weighting."""

__all__ = ["RegularSampler"]

from typing import Iterator, Optional

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree
from torch.utils.data import Sampler


class RegularSampler(Sampler):
    r"""
    PyTorch sampler that regularly samples points from a given set. The probability of sampling an already sampled
    point is reduced as well as that of its neighbors. Optionally, per-point weights can be provided to further
    influence point sampling.

    The regular sampling was originally proposed in `Thomas, Hugues. Learning New Representations for 3D Point Cloud \
    Semantic Segmentation. Diss. Université Paris Sciences et Lettres, 2019. \
    <https://pastel.hal.science/tel-02458455v1/file/2019PSLEM048_archivage.pdf>`__ This implementation extends the
    original approach with an optional weighting term per point.

    Args:
        points: The point set from which to sample. Only the first (up to) three dimensions per point are interpreted as
            coordinates.
        num_samples: The number of samples to be drawn from the point set in one iteration.
        radius: The radius used to determine the neighbors of a sampled point in order to reduce their probability of
            being sampled afterwards.
        point_weights: Importance weights for each point. The higher the weight, the higher the sampling priority of
            the respective point. Defaults to :code:`None`, which means that no additional weighting is used.
        dim: Number of coordinate dimensions to be used for the input points, neighborhood queries and sampled points.
            Defaults to :code:`2`. The actual dimension used is the minimum of :code:`dim` and number of coordinate
            dimensions of :code:`points`.
        generator: Numpy random generator to be used in sampling the next point. Defaults to :code:`None`, which means
            that the default numpy random generator is used.
        p: Which Minkowski p-norm to use for the neighborhood queries. Should be in the range :math:`[1, \infty]`.
            Defaults to :code:`2`.

    Raises:
        ValueError:
            | If :code:`points` does not consist of two dimensions.
            | If :code:`num_samples` is not a positive integer.
            | If :code:`radius` is not a positive number.
            | If :code:`point_weights` is given and does not consist of one dimension or does not
              have the same length as :code:`points`.
            | If :code:`point_weights` is given and does contain negative values or only zero values.
            | If :code:`dim` is not a positive integer.
            | If :code:`p` is a number smaller than one.

    Shape:
        - :code:`points`: :math:`(N, D)`
        - :code:`point_weights`: :math:`(N)`

          | where
          |
          | :math:`N` = number of points
          | :math:`D` = number of coordinate dimensions
    """

    def __init__(
        self,
        points: npt.NDArray,
        num_samples: int,
        radius: float,
        *,
        point_weights: Optional[npt.NDArray] = None,
        dim: int = 2,
        generator: Optional[np.random.Generator] = None,
        p: float = 2.0,
    ):
        super().__init__()

        if points.ndim != 2:
            raise ValueError(f"Points array must have two dimensions, given: {points.ndim}.")

        if num_samples < 1:
            raise ValueError(f"Number of samples must be at least one: {num_samples}.")

        if radius <= 0:
            raise ValueError(f"Radius must be a positive number: {radius}.")

        if point_weights is not None and (point_weights.ndim != 1 or len(point_weights) != len(points)):
            raise ValueError(
                f"Point weights array must have one dimension and same length as points array: "
                f"ndim {point_weights.ndim}, lengths {len(point_weights), len(points)}."
            )
        if point_weights is not None and (point_weights < 0).any():
            raise ValueError("Point weights must be non-negative.")
        if point_weights is not None and not (point_weights > 0).any():
            raise ValueError("At least one point weight must be positive.")

        if dim < 1:
            raise ValueError(f"Number of coordinate dimensions must be at least one, given: {dim}.")

        if p < 1:
            raise ValueError(f"Minkowski p-norm for neighborhood queries must be at least one, given: {p}.")

        self._points = points[:, :dim]

        self._point_weights = None
        if point_weights is not None:
            self._point_weights = point_weights / point_weights.sum()

        self._num_samples = num_samples
        self._radius = radius
        self._p = p
        self._generator = generator if generator is not None else np.random.default_rng()

        self._kd_tree = KDTree(self._points)

    def __iter__(self) -> Iterator[int]:
        """
        Returns an iterator over the sampler, which involves freshly sampling the points' initial potentials. Each call
        to the iterator yields the index of the next drawn point, thereby also updating the potentials of the drawn
        point and of its neighbors. If point weights are provided, points with larger weights are prioritized by
        comparing weight-adjusted potentials.
        """

        eps = 1e-6

        if self._point_weights is None:
            potentials = self._generator.uniform(0, eps, len(self._points))
        else:
            potentials = self._generator.exponential(scale=1.0 / self._point_weights)

        drawn_samples = 0

        while drawn_samples < self._num_samples:
            selected_idx = int(np.argmin(potentials))

            selected_point = self._points[selected_idx]
            indices = np.array(self._kd_tree.query_ball_point(selected_point, self._radius, p=self._p))
            neighbor_points = self._points[indices]
            squared_dists = np.expand_dims(selected_point, axis=0) - neighbor_points
            squared_dists = (squared_dists**2).sum(axis=-1)

            tukey_weights = (1 - squared_dists / self._radius**2) ** 2
            if self._point_weights is not None:
                tukey_weights = tukey_weights / self._point_weights[indices]
            potentials[indices] += tukey_weights
            drawn_samples += 1

            yield selected_idx

    def __len__(self) -> int:
        """
        Returns the number of samples to be drawn from the given set of points.
        """

        return self._num_samples
