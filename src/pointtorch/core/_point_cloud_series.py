""" A data series that represents a point cloud column. """  # pylint: disable=cyclic-import

__all__ = ["PointCloudSeries"]

from typing import Dict, Hashable, Iterable, Optional, Union

import numpy
import pandas


class PointCloudSeries(pandas.Series):
    """
    A data series that represents a point cloud column. Subclass of
    `pandas.Series <https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.html>`_.

    Args:
        identifier: Point cloud identifier. Defaults to `None`.
        x_max_resolution: Maximum resolution of the point cloud's x-coordinates in meter. Defaults to `None`.
        y_max_resolution: Maximum resolution of the point cloud's y-coordinates in meter. Defaults to `None`.
        z_max_resolution: Maximum resolution of the point cloud's z-coordinates in meter. Defaults to `None`.

    For a documentation of other parameters, see the documentation of \
        `pandas.Series <https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.html>`_.


    Attributes:
        identifier: Point cloud identifier.
        x_max_resolution: Maximum resolution of the point cloud's x-coordinates in meter.
        y_max_resolution: Maximum resolution of the point cloud's y-coordinates in meter.
        z_max_resolution: Maximum resolution of the point cloud's z-coordinates in meter.
    """

    _metadata = ["identifier", "x_max_resolution", "y_max_resolution", "z_max_resolution"]

    def __init__(
        self,
        data: Optional[Union[numpy.ndarray, Iterable, Dict, int, float, str]] = None,
        index: Optional[Union[pandas.Index, numpy.ndarray]] = None,
        dtype: Optional[Union[str, numpy.dtype, pandas.api.extensions.ExtensionDtype]] = None,
        name: Optional[Hashable] = None,
        copy: Optional[bool] = True,
        identifier: Optional[str] = None,
        x_max_resolution: Optional[float] = None,
        y_max_resolution: Optional[float] = None,
        z_max_resolution: Optional[float] = None,
    ) -> None:
        super().__init__(data=data, index=index, dtype=dtype, name=name, copy=copy)  # type: ignore[call-arg]
        self.identifier = identifier
        self.x_max_resolution = x_max_resolution
        self.y_max_resolution = y_max_resolution
        self.z_max_resolution = z_max_resolution

    @property
    def _constructor(self):
        return PointCloudSeries

    @property
    def _constructor_expanddim(self):
        # the import has to be inside the constructor to break the circular dependency between PointCloud and
        # PointCloudSeries
        from ._point_cloud import PointCloud  # pylint: disable=import-outside-toplevel

        return PointCloud
