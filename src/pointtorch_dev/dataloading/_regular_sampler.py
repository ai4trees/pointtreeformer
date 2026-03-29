"""PyTorch sampler with the objective of sampling points with good spatial coverage, optionally further influenced
by class-based weighting."""

__all__ = ["RegularSampler"]

from typing import Iterator, Optional

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree
from torch.utils.data import Sampler


class RegularSampler(Sampler):
    r"""
    PyTorch sampler that regularly samples points from a given set. The probability of sampling an already sampled
    point is reduced as well as that of its neighbors. Optionally, class weights and class labels can be provided to
    further influence point sampling.

    The regular sampling was originally proposed in `Thomas, Hugues. Learning New Representations for 3D Point Cloud \
    Semantic Segmentation. Diss. Université Paris Sciences et Lettres, 2019. \
    <https://pastel.hal.science/tel-02458455v1/file/2019PSLEM048_archivage.pdf>`__ This implementation extends the
    original approach with an optional class-based weighting.

    Args:
        points: The point set from which to sample. Only the first (up to) three dimensions per point are interpreted as
            coordinates.
        num_samples: The number of samples to be drawn from the point set in one iteration.
        radius: The radius used to determine the neighbors of a sampled point in order to reduce their probability of
            being sampled afterwards.
        class_labels: Class labels for each point. Defaults to :code:`None`, which means that no class-based weighting
            is used. Must not be :code:`None`, if :code:`class_weights` is not None.
        class_weights: Weights to indicate a class's importance. The higher the weight the higher the
            sampling probability of that class. To balance all classes, all entries of the weights array must be set to
            the same value. Defaults to :code:`None`, which means that no class-based weighting is used. Must not be
            :code:`None`, if :code:`class_labels` is not None.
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
            | If :code:`class_labels` is given but :code:`class_weights` is not, or vice versa.
            | If :code:`class_labels` is given and does not consist of one dimension or does not
              have the same length as :code:`points`.
            | If :code:`class_weights` is given and does not consist of one dimension.
            | If :code:`dim` is not a positive integer.
            | If :code:`p` is a number smaller than one.

    Shape:
        - :code:`points`: :math:`(N, D)`
        - :code:`class_labels`: :math:`(N)`
        - :code:`class_weights`: :math:`(C)`

          | where
          |
          | :math:`N = \text{ number of points }`
          | :math:`C = \text{ number of classes }`
          | :math:`D = \text{ number of coordinate dimensions }`
    """

    def __init__(
        self,
        points: npt.NDArray,
        num_samples: int,
        radius: float,
        *,
        class_labels: Optional[npt.NDArray] = None,
        class_weights: Optional[npt.NDArray] = None,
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

        if (class_labels is None) != (class_weights is None):
            raise ValueError("Class labels and class weights must be either both None or both set.")

        if class_labels is not None and (class_labels.ndim != 1 or len(class_labels) != len(points)):
            raise ValueError(
                f"Class label array must have one dimension and same length as points array:"
                f"ndim {class_labels.ndim}, lengths {len(class_labels), len(points)}."
            )

        if class_weights is not None and (class_weights.ndim != 1):
            raise ValueError(f"Class weights array must have one dimension, given: {class_weights.ndim}.")

        if dim < 1:
            raise ValueError(f"Number of coordinate dimensions must be at least one, given: {dim}.")

        if p < 1:
            raise ValueError(f"Minkowski p-norm for neighborhood queries must be at least one, given: {p}.")

        self._points = points[:, :dim]
        self._class_labels = class_labels

        if class_weights is not None:
            # set weights of classes that are absent in the labels to zero, so that these classes cannot be sampled
            class_weights *= np.isin(
                np.arange(len(class_weights)), np.unique(class_labels, sorted=False)  # type: ignore[arg-type]
            )
            self._class_weights = class_weights / class_weights.sum()
        else:
            self._class_weights = None

        self._num_samples = num_samples
        self._radius = radius
        self._p = p
        self._generator = generator if generator is not None else np.random.default_rng()

        self._kd_tree = KDTree(self._points)

    def __iter__(self) -> Iterator[int]:
        """
        Returns an iterator over the sampler, which involves freshly sampling the points' initial potentials. Each call
        to the iterator yields the index of the next drawn point, thereby also updating the potentials of the drawn
        point and of its neighbors. In case of class-based weighting, the selection comprises first to sample a class
        and then a point whose label matches the class.
        """

        potentials = self._generator.uniform(0, 1e-3, len(self._points))
        drawn_samples = 0

        while drawn_samples < self._num_samples:
            if self._class_weights is not None:
                selected_class = self._generator.choice(len(self._class_weights), p=self._class_weights)
                live_potentials = np.where(self._class_labels == selected_class, potentials, np.inf)
            else:
                live_potentials = potentials
            selected_idx = int(np.argmin(live_potentials))

            selected_point = self._points[selected_idx]
            indices = np.array(self._kd_tree.query_ball_point(selected_point, self._radius, p=self._p))
            neighbor_points = self._points[indices]
            squared_dists = np.expand_dims(selected_point, axis=0) - neighbor_points
            squared_dists = (squared_dists**2).sum(axis=-1)

            tukey_weights = (1 - squared_dists / self._radius**2) ** 2
            potentials[indices] += tukey_weights
            drawn_samples += 1

            yield selected_idx

    def __len__(self) -> int:
        """
        Returns the number of samples to be drawn from the given set of points.
        """

        return self._num_samples
