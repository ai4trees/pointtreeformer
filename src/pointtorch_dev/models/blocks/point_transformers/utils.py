"""Utility methods used by several Point Transformer architectures."""

__all__ = [
    "get_relative_positions",
    "get_padding_and_inverse",
    "serialize_point_cloud",
    "sparsify_point_cloud",
    "gather_neighbor_features",
    "gather_neighbor_coords",
]

import math
from typing import Literal, Optional, Tuple

import torch
import spconv.pytorch as spconv
from torch import nn

from pointtorch_dev.operations.torch.serialization import encode


def get_relative_positions(
    patch_size: int, grid_coords: torch.Tensor, serialization_order: torch.Tensor
) -> torch.Tensor:
    r"""
    For all patches and for each voxel in a patch, this method returns the relative positions of all voxels within that
    same patch.

    Args:
        patch_size: Number of voxels in each patch.
        grid_coords: Input grid coordinates.
        serialization_order: Order of the voxels in the serialized point cloud.

    Returns:
        Tensor that, for each patch and for each voxel in that patch, contains the positions
        of all voxels in the patch relative to that voxel.

    Raises:
        ValueError: If not every patch has been padded to be a multiple of :code:`patch size`.

    Shape:
        - :code:`grid_coords`: :math:`(V,3)`
        - :code:`serialization_order`: :math:`(V_{pad})`
        - Output: :math:`(P, K, K, 3)`

        | where
        |
        | :math:`V_{pad}` = \text{ number of voxels after padding}`
        | :math:`K = \text{ patch size}`
        | :math:`P = \text{ number of patches}`
        | :math:`V = \text{ number of voxels}`
    """
    grid_coords = grid_coords[serialization_order]
    if grid_coords.numel() % patch_size != 0:
        raise ValueError(
            "When relative positions are used, each patch has to be padded to be a multiple of the patch size."
        )
    grid_coords = grid_coords.reshape(-1, patch_size, 3)  # shape (P, K, 3)
    relative_positions = grid_coords.unsqueeze(2) - grid_coords.unsqueeze(1)
    return relative_positions  # shape (P, K, K, 3)


def get_padding_and_inverse(
    patch_size: int,
    point_cloud_sizes: torch.Tensor,
    pad_small_point_clouds: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    This method computes indices that can be used to pad each input point cloud to a multiple of the patch size, as well
    as indices to revert this operation, and the offsets of the patches after padding.
    The original implementation in the Point Transformer V3 only pads point clouds that have at least as many voxels as
    the patch size. The last patch is padded using the last voxels of the second-to-last patch, which is only possible
    if there are at least two patches.
    To improve the relative positional encoding (RPE) that is used by the Point Transformer V3 when flash attention is
    not available, the option to pad smaller point clouds was added: If a point cloud includes fewer voxels than a
    single patch, these voxels are repeated until the size of a full patch is reached.

    Args:
        patch_size: Number of voxels in each patch.
        point_cloud_sizes: Number of voxels in each point cloud in the batch.
        pad_small_point_clouds: Whether to apply padding to point clouds that contain less voxel than the patch size.
            Defaults to :code:`True`.

    Returns:
        Tuple of three tensors.

        - The first one contains the indices to be applied to the point cloud to obtain the padded point cloud.
        - The second one contains the indices to be applied to the padded point cloud to obtain the original \
          point cloud.
        - The third one contains the offsets of the patches after padding.

    Shape:
        - :code:`point_cloud_sizes`: :math:`(B)`
        - Output: :math:`((V_{pad}),(V), (O))`

        | where
        |
        | :math:`V_{pad} = \text{ number of voxels after padding}`
        | :math:`V = \text{ number of voxels}`
        | :math:`O = \text{ sum[ceil(point cloud size / patch_size) for all point clouds]}`
    """
    point_cloud_sizes_padded = (
        torch.div(
            point_cloud_sizes + patch_size - 1,
            patch_size,
            rounding_mode="trunc",
        )
        * patch_size
    )
    mask_pad = (point_cloud_sizes > patch_size) + pad_small_point_clouds
    point_cloud_sizes_padded = ~mask_pad * point_cloud_sizes + mask_pad * point_cloud_sizes_padded
    point_cloud_offsets = nn.functional.pad(point_cloud_sizes.cumsum(dim=0), (1, 0))
    point_cloud_offsets_padded = nn.functional.pad(torch.cumsum(point_cloud_sizes_padded, dim=0), (1, 0))
    padding_indices = torch.arange(point_cloud_offsets_padded[-1].item(), device=point_cloud_sizes.device)
    unpadding_indices = torch.arange(point_cloud_offsets[-1].item(), device=point_cloud_sizes.device)
    patch_offsets = []
    for i in range(len(point_cloud_sizes)):  # pylint: disable=consider-using-enumerate
        unpadding_indices[point_cloud_offsets[i] : point_cloud_offsets[i + 1]] += (
            point_cloud_offsets_padded[i] - point_cloud_offsets[i]
        )
        if point_cloud_sizes[i] != point_cloud_sizes_padded[i]:
            if point_cloud_sizes[i] < patch_size:
                indices = torch.arange(
                    point_cloud_offsets_padded[i].item(),
                    point_cloud_offsets_padded[i].item() + point_cloud_sizes[i].item(),
                )
                padding_indices[point_cloud_offsets_padded[i] : point_cloud_offsets_padded[i + 1]] = indices.repeat(
                    math.ceil(patch_size / point_cloud_sizes[i])
                )[:patch_size]
            else:
                padding_indices[
                    point_cloud_offsets_padded[i + 1]
                    - patch_size
                    + (point_cloud_sizes[i] % patch_size) : point_cloud_offsets_padded[i + 1]
                ] = padding_indices[
                    point_cloud_offsets_padded[i + 1]
                    - 2 * patch_size
                    + (point_cloud_sizes[i] % patch_size) : point_cloud_offsets_padded[i + 1]
                    - patch_size
                ]
        padding_indices[point_cloud_offsets_padded[i] : point_cloud_offsets_padded[i + 1]] -= (
            point_cloud_offsets_padded[i] - point_cloud_offsets[i]
        )
        patch_offsets.append(
            torch.arange(
                point_cloud_offsets_padded[i].item(),
                point_cloud_offsets_padded[i + 1].item(),
                step=patch_size,
                dtype=torch.int,  # flash attention requires 32-bit integers
                device=point_cloud_sizes.device,
            )
        )
    patch_offsets_torch = nn.functional.pad(
        torch.concat(patch_offsets), (0, 1), value=point_cloud_offsets_padded[-1].item()
    )
    return padding_indices, unpadding_indices, patch_offsets_torch


def serialize_point_cloud(  # pylint: disable=too-many-positional-arguments
    batch_indices: torch.Tensor,
    point_cloud_sizes: torch.Tensor,
    grid_coords: torch.Tensor,
    orders: Tuple[Literal["z", "z-trans", "hilbert", "hilbert-trans"], ...] = (
        "z",
        "z-trans",
    ),
    depth: Optional[int] = None,
    shuffle_orders: bool = False,
) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Compute a point cloud serialization based on a set of space-filling curves. This is used by the Point Transformer V3
    to generate serialized point clouds. The input point clouds are provided as voxels on a regular grid that is
    normalized so that the minimum coordinates are :math:`(0, 0, 0)`. For each provided space-filling curve, each voxel
    is assigned its index in the order the curve traverses the grid cells. This is the serialization code.
    The serialization code has two purposes: it allows computing the serialization order by shrinking the indices so
    that only filled voxels in the point clouds are considered, and it allows downsampling the serialized point cloud
    without having to recompute the serialization by generating a downsampled serialization code through bit shifting.

    Args:
        batch_indices: Indices indicating to which input point cloud each voxel in the batch belongs.
        point_cloud_sizes: Number of voxels contained in each input point cloud.
        grid_coords: Coordinates of the voxels on the grid.
        orders: Set of space-filling curves used to serialize the point clouds. Defaults to `("z", "z-trans")`.
        depth: Number of bits for each dimension to encode the serialization code in. This means the serialization
            can distinguish :math:`2^{depth}` voxels in each coordinate dimension, so :math:`2^{3 * depth}` voxels in
            total. Since downsampling is achieved by shifting bits out of the serialization code, this also determines
            the maximum possible stride the point clouds can be downsampled by. Must not be greater than 16.
            Defaults to the maximum bit length of the grid coords.
        shuffle_orders: Whether to randomly shuffle the serialization orders to prevent limiting the receptive field
            of each attention layer to a single pattern. This helps the model to generalize. Defaults to :code:`True`.

    Returns:
        Tuple of an int and three tensors.

        - The int is the number of bits the serialization is encoded in. Since downsampling is achieved by shifting \
          bits out of the serialization code, this determines the maximum possible stride the point clouds can be \
          downsampled by.
        - The first tensor contains encoded serializations of the point clouds. For each space-filling curve used to \
          serialize the point clouds, this tensor includes the index of each voxel in the point clouds in the \
          enumeration of all voxels on the grid (including empty voxels that are not part of the point clouds) along \
          that curve. This is used to determine the order of voxels in the serialization of the downsampled point \
          cloud without recomputing the serialization.
        - The second tensor contains the order of the voxels in the serialization.
        - The third tensor contains the inverse of the order of the voxels in the serialization: \
          By applying these indices to point clouds that have been ordered using the serialization order, \
          the unordered point clouds can be restored.

    Raises:
        ValueError: If :code:`depth` is greater than 16.
        ValueError: If the serialization code exceeds 63 bits.

    Shape:
        - :code:`batch_indices`: :math:`(V)`
        - :code:`point_cloud_sizes`: :math:`(B)`
        - :code:`grid_coords`: :math:`(V, 3)`
        - Output: :math:`(int, (S, V), (S, V), (S, V))`

        | where
        |
        | :math:`V = \text{ number of voxels}`
        | :math:`B = \text{ batch size}`
        | :math:`S = \text{ number of curves used for serialization}`
    """
    if depth is None:
        # Adaptive measure the depth of serialization cube (length = 2 ^ depth)
        depth = min(16, int(grid_coords.max()).bit_length())

    if depth * 3 + len(point_cloud_sizes).bit_length() > 63:
        raise ValueError("Maximum bit length for serialization code is 63 (int64).")
    # Here we follow OCNN and set the depth limitation to 16 (48bit) for the point position.
    # Although depth is limited to less than 16, we can encode a 655.36^3 (2^16 * 0.01) meter^3
    # cube with a grid size of 0.01 meter. We consider it is enough for the current stage.
    # We can unlock the limitation by optimizing the z-order encoding function if necessary.
    if depth > 16:
        raise ValueError("Bit length for serialization code is limited to 16.")

    # The serialization codes are arranged as following structures:
    # [Order1 ([n]),
    #  Order2 ([n]),
    #   ...
    #  OrderN ([n])] (k, n)
    code_list = [encode(grid_coords, batch_indices, depth, order=order_) for order_ in orders]
    code = torch.stack(code_list)
    del code_list
    order = torch.argsort(code)
    inverse = torch.zeros_like(order).scatter_(
        dim=1,
        index=order,
        src=torch.arange(0, code.shape[1], device=order.device).repeat(code.shape[0], 1),
    )

    if shuffle_orders:
        perm = torch.randperm(code.shape[0])
        code = code[perm]
        order = order[perm]
        inverse = inverse[perm]

    return depth, code, order, inverse


def sparsify_point_cloud(
    features: torch.Tensor,
    batch_indices: torch.Tensor,
    grid_coords: torch.Tensor,
    pad: int = 96,
) -> Tuple[torch.Tensor, spconv.SparseConvTensor]:
    r"""
    Generate a representation of the input point clouds as a SparseConvTensor. This is used by the Point Transformer V3
    to generate SparseConvTensors that are used as input for the sparse convolutional layer in the enhanced conditional
    positional encoding (xCPE) in the serialized attention blocks.

    Args:
        features: Input features.
        batch_indices: Indices indicating to which input point cloud each voxel in the batch belongs.
        grid_coords: Coordinates of the voxels on the grid. Grid coordinates must be normalized so that the
            minimum coordinates are :math:`(0, 0, 0)`.
        pad: Padding for the sparse shape of the SparseConvTensor. Defaults to 96.

    Returns:
        Tuple of the sparse shape of the SparseConvTensor and the SparseConvTensor itself,
        that is a representation of the input point clouds.

    Shape:
        - :code:`features`: :math:`(V, D)`
        - :code:`batch_indices`: :math:`(V)`
        - :code:`grid_coords`: :math:`(V, 3)`
        - Output: :math:`torch.Size, SparseConvTensor`

        | where
        |
        | :math:`V = \text{ number of voxels}`
        | :math:`D = \text{ number of feature channels}`

    """
    sparse_shape = torch.add(torch.max(grid_coords, dim=0).values, pad)
    sparse_conv_points = spconv.SparseConvTensor(
        features=features,
        indices=torch.cat([batch_indices.unsqueeze(-1).int(), grid_coords.int()], dim=1).contiguous(),
        spatial_shape=sparse_shape.tolist(),
        batch_size=batch_indices[-1].item() + 1,
    )
    return sparse_shape, sparse_conv_points


def gather_neighbor_features(
    features: torch.Tensor, neighbor_indices: torch.Tensor, padding_value: float = 0
) -> torch.Tensor:
    r"""
    Gathers features of neighbor points according to the specified neighbor indices.

    Args:
        features: Features of the support points.
        neighbor_indices: Indices of the neighbors of each point.
        padding_value: Padding value to be returned when a point has less than :math:`K` neighbors. Defaults to 0.

    Returns:
        Neighbor features. When a point has less than :math:`K` neighbors, the missing values are filled
        with the specified padding value.

    Shape:
        - :code:`features`: :math:`(N, D)`
        - :code:`neighbor_indices`: :math:`(N', K)`
        - Output: :math:`(N', K, D)`

        | where
        |
        | :math:`N = \text{ number of support points}`
        | :math:`N' = \text{ number of query points}`
        | :math:`D = \text{ number of feature channels}`
        | :math:`K = \text{ number of neighbors}`

    """
    _, k, d = neighbor_indices.shape[0], neighbor_indices.shape[1], features.shape[1]

    # Concatenate a zero vector to the features so that the last element can be used as a padding element
    features = torch.cat([features, features.new_full((1, d), fill_value=padding_value)], dim=0)

    if not features.requires_grad:
        extended_features = features.unsqueeze(-2).expand(-1, k, -1)
        extended_neighbor_indices = neighbor_indices.unsqueeze(-1).expand(-1, -1, d)
        return torch.gather(extended_features, 0, extended_neighbor_indices).view(-1, k, d)

    return torch.index_select(features, 0, neighbor_indices.view(-1)).view(-1, k, d)


def gather_neighbor_coords(
    coords_support_points: torch.Tensor,
    neighbor_indices: torch.Tensor,
    coords_query_points: Optional[torch.Tensor] = None,
    padding_value: float = 0,
) -> torch.Tensor:
    r"""
    Gathers coordinates of neighbor points according to the specified neighbor indices.

    Args:
        coords_support_points: Coordinates of the support points.
        neighbor_indices: Indices of the neighbors of each point.
        coords_query_points: Coordinates of the query points. Defaults to :code:`None`, which means that the support
            points are used as query points.
        padding_value: Padding value to be returned when a point has less than :math:`K` neighbors. Defaults to 0.

    Returns:
        Neighbor coordinates. The neighbor coordinates are normalized by subtracting the coordinates of the query
        points. When a point has less than :math:`K` neighbors, the missing values are filled with the specified padding
        value.

    Shape:
        - :code:`coords_support_points`: :math:`(N, 3)`
        - :code:`neighbor_indices`: :math:`(N', K)`
        - :code:`coords_query_points`: :math:`(N', 3)`
        - Output: :math:`(N', K, 3)`

        | where
        |
        | :math:`N = \text{ number of support points}`
        | :math:`N' = \text{ number of query points}`
        | :math:`K = \text{ number of neighbors}`
    """

    if coords_query_points is None:
        coords_query_points = coords_support_points

    _, k = neighbor_indices.shape

    # Concatenate coordinates with zero vector so that last element can be used as padding element
    coords = torch.cat(
        [
            coords_support_points,
            coords_support_points.new_full((1, 3), fill_value=padding_value),
        ],
        dim=0,
    )

    # Gather neighbor coordinates
    if not coords.requires_grad:
        extended_coords = coords.unsqueeze(-2).expand(-1, k, -1)
        extended_neighbor_indices = neighbor_indices.unsqueeze(-1).expand(-1, -1, 3)
        neighbor_coords = torch.gather(extended_coords, 0, extended_neighbor_indices).view(-1, k, 3)
    else:
        neighbor_coords = torch.index_select(coords, 0, neighbor_indices.view(-1)).view(-1, k, 3)  # (N', K, 3)
    # Normalize neighbor coordinates
    neighbor_coords = neighbor_coords - coords_query_points.unsqueeze(1)

    # Set coordinates of missing neighbors to zero
    invalid_neighbor_index = len(coords_support_points)
    mask = neighbor_indices != invalid_neighbor_index
    neighbor_coords = neighbor_coords * mask.unsqueeze(dim=-1)

    return neighbor_coords
