"""Serialization of voxelized point clouds using the Hilbert curve."""

__all__ = ["encode"]

from math import ceil, log2

import torch


def gray_code_to_binary(gray_code: torch.Tensor, num_bits: int = 64) -> torch.Tensor:
    r"""
    Convert a tensor of Gray-code-encoded integers into a tensor of binary-encoded integers.

    Args:
        gray_code: Tensor of Gray-code-encoded integers.
        num_bits: Maximum bit length of the input integers. This is used to limit the number of operations needed for
            the conversion. Defaults to 64.

    Returns:
        Tensor containing the input values encoded in binary code.

    Shape:
        - :code:`gray_code`: :math:`(N)`
        - Output: :math:`(N)`

        | where
        |
        | :math:`N = \text{ number of encoded integers}`
    """
    # Loop the log2(bits) number of times necessary, with shift and xor.
    shift = 2 ** int(ceil(log2(num_bits)) - 1)
    while shift > 0:
        gray_code = torch.bitwise_xor(gray_code, gray_code >> shift)
        shift = shift // 2
    return gray_code


def encode(grid_coords: torch.Tensor, depth: int = 16) -> torch.Tensor:  # pylint: disable=too-many-locals
    r"""
    Encode coordinates of voxels in a grid into hilbert integers.

    This is a vectorized-ish version of the Hilbert curve implementation by John Skilling as described in:
    `Skilling, John. "Programming the Hilbert curve." AIP Conference Proceedings. Vol. 707. No. 1. American Institute \
    of Physics, 2004. <https://doi.org/10.1063/1.1751381>`__.

    Args:
        grid_coords: Input grid coordinates. Values must be non-negative 64-bit integers.
        depth: The depth of the code along each coordinate dimension, i.e., the leading :code:`depth` bits of the
            integer representation of each coordinate value are used to compute the code. Must not be greater than 16.
            Defaults to 16.

    Returns:
        Tensor containing grid coordinates encoded as Hilbert integers. For each input voxel,
        this tensor contains its index in the order the voxels on the grid are visited by the hilbert curve.

    Raises:
        ValueError: If :code:`depth` is greater than 16.

    Shape:
        - :code:`grid_coords`: :math:`(V, D)`
        - Output: :math:`(V)`

        | where
        |
        | :math:`V = \text{ number of voxels}`
        | :math:`D = \text{ dimensionality of the grid}`

    """
    # Keep around the original shape for later.
    original_shape = grid_coords.shape
    bitpack_mask = 1 << torch.arange(0, 8, device=grid_coords.device)
    bitpack_mask_reversed = bitpack_mask.flip(-1)

    num_dims = original_shape[-1]

    if num_dims * depth > 63:
        raise ValueError(
            f"Hilbert encoding with num_dims={num_dims} and depth={depth} would require "
            f"{num_dims * depth} bits total, which can not be encoded in a 64-bit integer."
        )

    # Treat the grid coords as 64-bit unsigned integers and then split them up into
    # a sequence of uint8s.  Preserve the association by dimension.
    byte_grid_coords = grid_coords.long().reshape((-1,)).view(torch.uint8).reshape((-1, num_dims, 8)).flip(-1)

    # Now turn these into bits and truncate to num_bits.
    bit_gray_code = (
        byte_grid_coords.unsqueeze(-1).bitwise_and(bitpack_mask_reversed).ne(0).byte().flatten(-2, -1)[..., -depth:]
    )

    # Run the decoding process the other way.
    # Iterate forwards through the bits.
    for bit in range(0, depth):
        # Iterate forwards through the dimensions.
        for dim in range(0, num_dims):
            # Identify which ones have this bit active.
            mask = bit_gray_code[:, dim, bit]

            # Where this bit is on, invert the 0 dimension for lower bits.
            bit_gray_code[:, 0, bit + 1 :] = torch.logical_xor(bit_gray_code[:, 0, bit + 1 :], mask[:, None])

            # Where the bit is off, exchange the lower bits with the 0 dimension.
            to_flip = torch.logical_and(
                torch.logical_not(mask[:, None]).repeat(1, bit_gray_code.shape[2] - bit - 1),
                torch.logical_xor(bit_gray_code[:, 0, bit + 1 :], bit_gray_code[:, dim, bit + 1 :]),
            )
            bit_gray_code[:, dim, bit + 1 :] = torch.logical_xor(bit_gray_code[:, dim, bit + 1 :], to_flip)
            bit_gray_code[:, 0, bit + 1 :] = torch.logical_xor(bit_gray_code[:, 0, bit + 1 :], to_flip)

    # Now flatten out.
    bit_gray_code = bit_gray_code.swapaxes(1, 2).reshape((-1, depth * num_dims))

    # Pad back out to 64 bits.
    extra_dims = 64 - depth * num_dims
    padded_bit_gray_code = torch.nn.functional.pad(bit_gray_code, (extra_dims, 0), "constant", 0)

    # Convert binary values into uint8s.
    byte_gray_code = (
        (padded_bit_gray_code.flip(-1).reshape((-1, 8, 8)) * bitpack_mask).sum(2).squeeze().type(torch.uint8)
    )

    # Convert uint8s into uint64s.
    gray_code = byte_gray_code.view(torch.int64).squeeze()

    # Convert Gray back to binary.
    code = gray_code_to_binary(gray_code)

    return code
