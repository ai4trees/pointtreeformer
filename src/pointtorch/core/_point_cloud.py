""" Point cloud object. """

__all__ = ["PointCloud"]

from typing import Dict, Iterable, Optional, Union

import numpy
import pandas

from ._point_cloud_series import PointCloudSeries


class PointCloud(pandas.DataFrame):
    """Point cloud object. Subclass of
    `pandas.DataFrame <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html>`_

    Args:
        identifier: Point cloud identifier. Defaults to `None`.
        x_max_resolution: Maximum resolution of the point cloud's x-coordinates in meter. Defaults to `None`.
        y_max_resolution: Maximum resolution of the point cloud's y-coordinates in meter. Defaults to `None`.
        z_max_resolution: Maximum resolution of the point cloud's z-coordinates in meter. Defaults to `None`.

    For a documentation of other parameters, see the documentation of \
   `pandas.DataFrame <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html>`_.

    Attributes:
        identifier: Point cloud identifier.
        x_max_resolution: Maximum resolution of the point cloud's x-coordinates in meter.
        y_max_resolution: Maximum resolution of the point cloud's y-coordinates in meter.
        z_max_resolution: Maximum resolution of the point cloud's z-coordinates in meter.
    """

    _metadata = ["identifier", "x_max_resolution", "y_max_resolution", "z_max_resolution"]

    def __init__(
        self,
        data: Union[numpy.ndarray, Iterable, Dict, pandas.DataFrame],
        index: Optional[Union[pandas.Index, numpy.ndarray]] = None,
        columns: Optional[Union[pandas.Index, numpy.ndarray]] = None,
        dtype: Optional[numpy.dtype] = None,
        copy: Optional[bool] = True,
        identifier: Optional[str] = None,
        x_max_resolution: Optional[float] = None,
        y_max_resolution: Optional[float] = None,
        z_max_resolution: Optional[float] = None,
    ) -> None:
        super().__init__(data=data, index=index, columns=columns, dtype=dtype, copy=copy)  # type: ignore[call-arg]
        self.identifier = identifier
        self.x_max_resolution = x_max_resolution
        self.y_max_resolution = y_max_resolution
        self.z_max_resolution = z_max_resolution

    @property
    def _constructor(self):
        return PointCloud

    @property
    def _constructor_sliced(self):
        return PointCloudSeries

    def xyz(self) -> numpy.ndarray:
        """
        Returns:
            x, y, and z coordinates of the points in the point cloud.

        Raises:
            RuntimeError: if "x", "y", or "z" are not in `self.columns`.
        """

        if "x" not in self.columns or "y" not in self.columns or "z" not in self.columns:
            raise RuntimeError("")

        return self[["x", "y", "z"]].to_numpy()
