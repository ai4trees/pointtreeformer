""" Point cloud data structure used for I/O. """

__all__ = ["PointCloudIoData"]

from typing import NamedTuple, Optional

import pandas


class PointCloudIoData(NamedTuple):
    """Point cloud data structure used ."""

    data: pandas.DataFrame
    identifier: Optional[str] = None
    x_max_resolution: Optional[float] = None
    y_max_resolution: Optional[float] = None
    z_max_resolution: Optional[float] = None
