"""Serialization of voxelized point clouds using the Z-order curve."""

__all__ = ["encode"]

from typing import Tuple

import torch

from ._singleton import Singleton


class ZOrderLookupTable(metaclass=Singleton):
    """
    A class to handle encoding and decoding of coordinates using lookup tables.
    """

    def __init__(self):
        device = torch.device("cpu")
        self._encode = {device: self.generate_encode_lookup_table(8)}

    def get_encode_lookup_table(
        self, device: torch.device = torch.device("cpu")
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Returns the encoding lookup table for the given device.

        Args:
            device: The device for which to get the lookup table. Defaults to :code:`"cpu"`.

        Returns:
            A tuple of three tensors representing the lookup tables for each coordinate dimension.

        Shape:
            - Output: :math:`((E), (E), (E))`

            | where
            |
            | :math:`E = \text{ number of entries of the lookup table}`
        """
        if device not in self._encode:
            cpu = torch.device("cpu")
            self._encode[device] = tuple(e.to(device) for e in self._encode[cpu])
        return self._encode[device]

    @staticmethod
    def generate_encode_lookup_table(
        depth: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Generate lookup tables for Z-order encoding by encoding a range of numbers in each coordinate dimension.

        Args:
            depth: The depth of the lookup table, i.e., the leading `depth` bits of the integer
                representation of each coordinate value can be encoded using the lookup tables. This also determines the
                size of the lookup table. :code:`depth` must be smaller or equal to 16. Defaults to 8.

        Returns:
            A tuple of three tensors representing the lookup tables for each
                coordinate dimension.

        Shape:
             - Output: :math:`((E), (E), (E))`

            | where
            |
            | :math:`E = \text{ number of entries of the lookup table}`
        """
        size = 2**depth
        value_range = torch.arange(size, dtype=torch.int64)
        lookup_table = torch.zeros(size, dtype=torch.int64)
        for i in range(depth):
            mask = 1 << i
            lookup_table = lookup_table | ((value_range & mask) << (2 * i))
        lookup_table_x = lookup_table << 2
        lookup_table_y = lookup_table << 1
        lookup_table_z = lookup_table << 0
        return lookup_table_x, lookup_table_y, lookup_table_z


def encode(grid_coords: torch.Tensor, depth: int = 16) -> torch.Tensor:
    r"""
    Using a space-filling Z-curve, i.e., the 1-dimensional code is obtained by interleaving the binary coordinate values
    of the three dimensions. For the first eight bits, the codes are obtained from precomputed lookup tables.
    If :code:`batch_indices` are provided, their binary representation is prepended to the Z-order codes so that points
    belonging to different point clouds in a batch receive different codes.

    Args:
        grid_coords: Input grid coordinates.
            Values must be non-negative 64-bit integers.
        depth: The depth of the code along each coordinate dimension, i.e., the leading :code:`depth` bits of the
            integer representation of each coordinate value are used to compute the code. Must not be greater than 16.
            Defaults to 16.

    Returns:
        Z-order encoded grid coordinates.

    Raises:
        ValueError: If :code:`depth` exceeds 16.

    Shape:
        - :code:`grid_coords`: :math:`(V, 3)`
        - Output: :math:`(V)`

        | where
        |
        | :math:`V = \text{ number of voxels}`

    """
    if depth > 16:
        raise ValueError("Encoding depth for Z-order encoding must not exceed 16.")
    lookup_table_x, lookup_table_y, lookup_table_z = ZOrderLookupTable().get_encode_lookup_table(grid_coords.device)
    x, y, z = grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]

    # the lookup table can only be used for up to 8 bits at a time, so only the first 8 bits are considered here
    mask = 255 if depth > 8 else (1 << depth) - 1
    code = lookup_table_x[x & mask] | lookup_table_y[y & mask] | lookup_table_z[z & mask]
    # if there are more than 8 bits, a second step uses the lookup tables for them
    if depth > 8:
        mask = (1 << (depth - 8)) - 1
        code16 = lookup_table_x[(x >> 8) & mask] | lookup_table_y[(y >> 8) & mask] | lookup_table_z[(z >> 8) & mask]
        code = code16 << 24 | code

    return code
