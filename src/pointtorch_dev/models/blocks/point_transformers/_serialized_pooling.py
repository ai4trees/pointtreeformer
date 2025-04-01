"""Serialized pooling module of the PointTransformerV3 architecture."""

__all__ = ["SerializedPooling"]

from math import ceil
from typing import Callable, Literal, Optional, Tuple, Type, Union

import spconv.pytorch as spconv
import torch
import torch_scatter
from torch import nn

from .utils import sparsify_point_cloud


class SerializedPooling(nn.Module):
    r"""
    SerializedPooling module for the PointTransformer V3. It uses the serialization code, which encodes the enumeration
    of voxels along space-filling curves, to generate downsampled serialized point clouds. It then uses a feature
    projection with optional normalization and activation layers to project features into a higher dimension and pools
    features onto the downsampled point clouds using a reduction function. Serialized Pooling supports the
    :code:`shuffle_orders` mechanism: The different serialization orders used to serialize the point clouds can be
    shuffled, which prevents limiting the receptive field of each attention layer to a single pattern and helps the
    PointTransformerV3 to generalize.

    Args:
        input_dim: The number of input feature channels.
        output_dim: The number of output feature channels.
        stride: The factor that is used to determine the voxel size in the downsampled point cloud: Groups of
            :math:`stride^3` neighboring voxels of the input point clouds are merged into a single voxel of the
            downsampled output point cloud. Must be a power of two since the aggregation of voxels is implemented
            using bit shifting applied to the serialization code. Defaults to 2.
        norm_layer: Type of the normalization layer used in the feature projection. Defaults to :code:`None`.
        activation_layer: Type of the activation layer used in the feature projection. Defaults to :code:`None`.
        reduce: Reduction operation used to pool the features of all voxels merged into a single voxel: :code:`"sum"` |
            :code:`"mean"` | :code:`"min"` | :code:`"max"`. Defaults to :code:`"max"`.
        shuffle_orders: Whether to randomly shuffle the serialization orders to prevent limiting the receptive field
            of each attention layer to a single pattern. This helps the model to generalize. Defaults to :code:`True`.

    Raises:
        ValueError: If stride used for serializes pooling is not a power of 2 or if :code:`reduce` is set to an invalid
        value.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        stride: int = 2,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        activation_layer: Optional[Union[Type[nn.GELU], Type[nn.ReLU]]] = None,
        reduce: Literal["sum", "mean", "min", "max"] = "max",
        shuffle_orders: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        if bin(stride).count("1") != 1:
            raise ValueError("All strides used for serialized pooling have to be powers of 2.")

        self.stride = stride
        reduction_functions = ["sum", "mean", "min", "max"]
        if reduce not in reduction_functions:
            raise ValueError(
                f"{reduce} is not a valid reduction function. Possible reduction functions are: {reduction_functions}."
            )
        self.reduce = reduce
        self.shuffle_orders = shuffle_orders

        self.feature_projection = nn.Linear(input_dim, output_dim)
        self.norm_layer = None if norm_layer is None else norm_layer(output_dim)
        self.activation_layer = None if activation_layer is None else activation_layer()

    def forward(  # pylint: disable=too-many-positional-arguments, disable=too-many-locals
        self,
        features: torch.Tensor,
        batch_indices: torch.Tensor,
        grid_coords: torch.Tensor,
        serialization_depth: int,
        serialization_code: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        spconv.SparseConvTensor,
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        r"""
        Forward pass of the serialized pooling module.

        Args:
            features: Input features.
            batch_indices: Indices indicating to which input point cloud each voxel in the batch belongs.
            grid_coords: Coordinates of the voxels on the grid. Grid coordinates must be normalized so that the
                minimum coordinates are :math:`(0, 0, 0)`.
            serialization_depth: Number of bits the serialization code is encoded in. Since downsampling is achieved
                by shifting bits out of the serialization code, this determines the maximum possible stride the
                point clouds can still be downsampled by.
            serialization_code: Encoded serializations of the point clouds. For each space-filling curve that was
                used to serialize the point clouds, this tensor includes the index of each voxel in the point clouds in
                the enumeration of all voxels on the grid (including empty voxels that are not part of the point clouds)
                along that curve. This is used to determine the order of voxels in the serialization of the
                downsampled point cloud without recomputing the serialization.

        Returns:
            Tuple of eight tensors, a SparseConvTensor, and an int:

                - The first tensor contains the encoded features of the downsampled point cloud.
                - The second tensor contains indices indicating to which downsampled point clouds each point belongs.
                - The third tensor contains the number of voxels contained in each downsampled point cloud.
                - The fourth tensor contains the coordinates of the voxels on the grid in the downsampled point clouds.
                - The SparseConvTensor is a representation of the downsampled output voxels as an SparseConvTensor. \
                  It does not contain the current features and must be updated before being used.
                - The int represents the remaining serialization depth in the downsampled point clouds (see input).
                - The fifth tensor contains the serialization codes of the downsampled point clouds (see input).
                - The sixth tensor contains the order of the voxels in the downsampled point cloud in the \
                  serialization for each curve used to serialize the point clouds.
                - The seventh tensor contains the inverse of the order of the voxels in the downsampled point cloud \
                  in the serialization for each curve used to serialize the point clouds.
                - The eighth tensor contains the indices of the voxels in the downsampled point clouds each voxel in \
                  the input point clouds belongs to.

        Shape:
            - :code:`features`: :math:`(V, D)`
            - :code:`batch_indices`: :math:`(V)`
            - :code:`grid_coords`: :math:`(V, 3)`
            - :code:`serialization_code`: :math:`(S, V)`
            - Output: :math:`((V', D), (V'), (B), (V', 3), SparseConvTensor, int, (S, V'), (S, V'), (S, V'), (V))`

            | where
            |
            | :math:`V = \text{ number of voxels before downsampling}`
            | :math:`V' = \text{ number of voxels after downsampling}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`S = \text{ number of curves used for serialization}`
            | :math:`B = \text{ batch size}`
        """
        pooling_depth = (ceil(self.stride) - 1).bit_length()
        pooling_depth = min(pooling_depth, serialization_depth)

        # The serialization code contains the indices of each voxel in the serialization.
        # Since curves like the Z-order curve or the hilbert curve traverse one 2x2x2 cube at a time,
        # the serialization indices of voxels within such a cube only differ in the last three bits.
        # By shifting these bits out, the serialization indices of these voxels are mapped to the same value.
        # These voxels are then clustered to a voxel in the downsampled point cloud.
        serialization_code = serialization_code >> pooling_depth * 3
        _, voxel_indices, counts = torch.unique(
            serialization_code[0],
            sorted=True,
            return_inverse=True,
            return_counts=True,
        )
        # sorted voxel indices, for torch_scatter.segment_csr
        indices = torch.argsort(voxel_indices)
        # ranges of clustered sorted voxels, for torch_scatter.segment_csr
        voxel_ranges = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        # get index of the first voxel of each cluster
        head_indices = indices[voxel_ranges[:-1]]
        # generate code, order, and inverse for the downsampled point cloud
        serialization_code = serialization_code[:, head_indices]
        serialization_order = torch.argsort(serialization_code)
        serialization_inverse = torch.zeros_like(serialization_order).scatter_(
            dim=1,
            index=serialization_order,
            src=torch.arange(0, serialization_code.shape[1], device=serialization_order.device).repeat(
                serialization_code.shape[0], 1
            ),
        )

        if self.shuffle_orders:
            permutation = torch.randperm(serialization_code.shape[0])
            serialization_code = serialization_code[permutation]
            serialization_order = serialization_order[permutation]
            serialization_inverse = serialization_inverse[permutation]

        # collect information
        features = torch_scatter.segment_csr(
            self.feature_projection(features)[indices], voxel_ranges, reduce=self.reduce
        )
        batch_indices = batch_indices[head_indices]
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
        grid_coords = grid_coords[head_indices] >> pooling_depth
        serialization_depth = serialization_depth - pooling_depth

        if self.norm_layer is not None:
            features = self.norm_layer(features)
        if self.activation_layer is not None:
            features = self.activation_layer(features)

        _, sparse_conv_points = sparsify_point_cloud(
            features=features, batch_indices=batch_indices, grid_coords=grid_coords
        )

        return (
            features,
            batch_indices,
            point_cloud_sizes,
            grid_coords,
            sparse_conv_points,
            serialization_depth,
            serialization_code,
            serialization_order,
            serialization_inverse,
            voxel_indices,
        )
