""" Mypy stubs for the jakteristiks package. """

from typing import Optional, List, Literal

import numpy

from .ckdtree import cKDTree

def compute_features(
    points: numpy.ndarray,
    search_radius: float,
    *,
    kdtree: Optional[cKDTree] = ...,
    num_threads: int = ...,
    max_k_neighbors: int = ...,
    euclidean_distance: bool = ...,
    feature_names: Optional[List[Literal["verticality"]]] = ...,
    eps: float = ...,
) -> numpy.ndarray: ...
