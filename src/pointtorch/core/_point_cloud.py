""" Point cloud object. """

__all__ = ["PointCloud"]

from typing import Optional, Union

import numpy
import pandas


class PointCloud:
    """Point cloud object.

    Args:
        data: Point cloud data. Must at least contain the columns x, y, and z.
        identifier: Point cloud identifier.
        x_max_resolution: Maximum resolution of the point cloud's x-coordinates in meter. Defaults to `None`.
        y_max_resolution: Maximum resolution of the point cloud's y-coordinates in meter. Defaults to `None`.
        z_max_resolution: Maximum resolution of the point cloud's z-coordinates in meter. Defaults to `None`.

    Attributes:
        x_max_resolution: Maximum resolution of the point cloud's x-coordinates in meter.
        y_max_resolution: Maximum resolution of the point cloud's y-coordinates in meter.
        z_max_resolution: Maximum resolution of the point cloud's z-coordinates in meter.
    """

    _supported_columns = ["x", "y", "z", "r", "g", "b", "intensity", "classification", "instance", "distancetodtm"]

    def __init__(
        self,
        data: pandas.DataFrame,
        identifier: str,
        x_max_resolution: Optional[float] = None,
        y_max_resolution: Optional[float] = None,
        z_max_resolution: Optional[float] = None,
    ) -> None:
        self.identifier = identifier
        self.update_data(data)

        self.x_max_resolution = x_max_resolution
        self.y_max_resolution = y_max_resolution
        self.z_max_resolution = z_max_resolution

    def __len__(self) -> int:
        """
        Returns:
            Number of points in the point cloud.
        """

        return len(self._data)

    def __getitem__(self, column: str) -> pandas.Series:
        """
        Retrieves a column of the point cloud.

        Args:
            column: Name of the column to retrieve.

        Returns:
            Point cloud column.
        """

        return self._data[column]

    def __setitem__(self, column: str, column_values: Union[numpy.ndarray, pandas.Series]) -> None:
        """Updates a column of the point cloud.

        Args:
             column: Name of the column to update.
             column_values: New column values.
        """
        if column not in PointCloud._supported_columns:
            raise ValueError(f"The column {column} is not supported.")

        self._data[column] = column_values

    def update_data(self, data: pandas.DataFrame) -> None:
        """
        Updates the data of the point cloud.

        Args:
            data: Point cloud data. Must at least contain the columns x, y, and z.
        """
        data = data.rename(columns=str.lower)
        if "x" not in data.columns or "y" not in data.columns or "z" not in data.columns:
            raise ValueError("A point cloud must at least contain xyz-coordinates.")
        unsupported_columns = set(data.columns).difference(set(PointCloud._supported_columns))
        if len(unsupported_columns) > 0:
            raise ValueError(f"The point cloud contains the unsupported columns: {unsupported_columns}")

        self._data = data

    def xyz(self) -> pandas.DataFrame:
        """
        Returns:
            x, y, and z coordinates of the points in the point cloud.
        """

        return self._data[["x", "y", "z"]]

    def to_pandas(self) -> pandas.DataFrame:
        """
        Returns:
            Point cloud represented as pandas.DataFrame.
        """
        return self._data

    def to_numpy(self) -> numpy.ndarray:
        """
        Returns:
            Point cloud represented as numpy.ndarray.
        """
        return self._data.to_numpy()
