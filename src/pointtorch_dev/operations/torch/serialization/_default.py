"""Serialization of voxelized point clouds using different space-filling curves."""

__all__ = ["encode"]

from typing import Literal, Optional

import torch

from ._hilbert import encode as hilbert_encode
from ._z_order import encode as z_order_encode


@torch.inference_mode()
def encode(
    grid_coords: torch.Tensor,
    batch_indices: Optional[torch.Tensor] = None,
    depth: int = 16,
    order: Literal["z", "z-trans", "hilbert", "hilbert-trans"] = "z",
) -> torch.Tensor:
    r"""
    Encodes the grid coordinates using either Z-order curve or Hilbert curve.

    Args:
        grid_coords: Input grid coordinates.
        batch_indices: Optional batch indices for the points. If provided, these are used to create a batched code.
        depth: The depth of the code along each coordinate dimension, i.e., the leading :code:`depth` bits of the
            integer representation of each coordinate value are used to compute the code. Must not be greater than 16.
            Defaults to 16.
        order: The type of curve to use for encoding: :code:`"z"`, :code:`"z-trans"`, :code:`"hilbert"`,
            :code:`"hilbert-trans"`. Defaults to :code:`"z"`.

    Returns:
        Encoded coordinates as a long tensor.

    Raises:
        ValueError: If :code:`depth` is greater that 16.
        NotImplementedError: If :code:`order` is set to an invalid value.

    Shape:
        - :code:`grid_coords`: :math:`(V, 3)`
        - Output: :math:`(V)`

        | where :math:`V = \text{ number of voxels}`
    """
    if depth > 16:
        raise ValueError("Encoding depth must not exceed 16.")

    # Normalize grid coords to non-negative 64-bit integers
    grid_coords = (grid_coords - grid_coords.min(dim=0).values).long()

    if order == "z":
        code = z_order_encode(grid_coords, depth=depth)
    elif order == "z-trans":
        code = z_order_encode(grid_coords[:, [1, 0, 2]], depth=depth)
    elif order == "hilbert":
        code = hilbert_encode(grid_coords, depth=depth)
    elif order == "hilbert-trans":
        code = hilbert_encode(grid_coords[:, [1, 0, 2]], depth=depth)
    else:
        possible_orders = {"z", "z-trans", "hilbert", "hilbert-trans"}
        raise NotImplementedError(
            f'Invalid order argument "{order}" for the serialization. Possible orders are: ' f"{possible_orders}."
        )
    # Since the depth is not greater than 16, up to 48 bits are used to encode 3 dimensions,
    # which leaves 16 bits to store the batch indices
    if batch_indices is not None:
        code = code | batch_indices.long() << 48
    return code
