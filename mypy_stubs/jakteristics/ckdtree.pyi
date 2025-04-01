"""Mypy stubs for the jakteristiks.cKDTree class."""

from typing import Optional

import numpy

class cKDTree:
    """Mypy stubs for the jakteristiks.cKDTree class."""

    def __init__(
        self,
        data: numpy.ndarray,
        leafsize: int = ...,
        compact_nodes: bool = ...,
        copy_data: bool = ...,
        balanced_tree: bool = ...,
        boxsize: Optional[float] = ...,
    ):
        ...
