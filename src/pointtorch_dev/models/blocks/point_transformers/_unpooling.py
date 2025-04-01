"""Unpooling module for Point Transformer architectures."""

__all__ = ["UnpoolWithSkip"]

from collections import OrderedDict
from typing import Callable, Literal, Optional, Type, Union, cast

import torch
from torch import nn

from .._batch_norm import BatchNorm
from ._interpolate_features import interpolate_features


class UnpoolWithSkip(nn.Module):
    r"""
    Generalization of the unpooling methods of the PointTransformer (PTV1), PointTransformerV2 (PTV2), and
    PointTransformerV3 (PTV3). It implements unpooling with an optional skip connection, the choice between the two
    unpooling methods :code3:`"map"` (used by PTV1, also implemented by PTV2) and :code:`"interpolate"` (used by PTV2
    and PTV3), and the option to choose between different layer types for the normalization and activation layer in the
    skip connection (added by PTV3).

    In the :code:`"map"` method, the grid-based pooling is reversed. To unpool the downsampled point set :math:`M` back
    to :math:`M_{up}`, the grid cells of each point in :math:`M_{up}` are recorded during the pooling process, and the
    features of the point from :math:`M` that is located in same grid cell are retrieved. Given grid cells
    :math:`[M_1, M_2, ..., M_N]`, the features of the points in :math:`M_{up}` are obtained using the following formula:

    :math:`f_{up_i} = f_j`, if :math:`p_i \in M_j`

    This formula obtains the upsampled feature vector :math:`f_{up_i}` of point :math:`p_i` in the upsampled point set
    :math:`M_{up}` by retrieving the corresponding feature vector :math:`f_j` of point :math:`p_j` in the downsampled
    point set :math:`M`, where :math:`p_i \in M_j` and :math:`M_j` is the grid cell that contains :math:`p_j`.

    In the :code:`"interpolate"` method, the kNN of each point in the upsampled point cloud are retrieved from the
    downsampled point cloud and their features are interpolated. During interpolation, the point features are weighted
    by their inverse distance.

    Args:
        input_dim: The number of input feature channels.
        skip_dim: The number of skip feature channels.
        output_dim: The number of output feature channels.
        num_neighbors: Number of neighbor points to retrieve for each point. Only used when :code:`strategy` is
            :code:`"interpolate"`. Defaults to 3.
        use_skip: Whether to use skip connection. Defaults to :code:`True`.
        strategy: The unpooling method to be used: :code:`"map"` | :code:`"interpolate"`. In the :code:`"map"` strategy,
            the grid subsampling is reversed and the features of a point in the low-resolution point cloud are used as
            features for all points of the high-resolution point cloud that are located in the same grid cell.
            In the :code:`"interpolate"` strategy, the kNN of each point in the high-resolution point cloud are
            retrieved from the low-resolution point cloud and their features are interpolated.
            Defaults to :code:`"map"` .

    Raises:
        ValueError: If :code:`strategy` is set to an invalid value.
    """

    def __init__(
        self,
        input_dim: int,
        skip_dim: int,
        output_dim: int,
        *,
        num_neighbors: int = 3,
        use_skip: bool = True,
        strategy: Literal["interpolate", "map"] = "map",
        norm_layer: Optional[Callable[[int], nn.Module]] = BatchNorm,
        activation_layer: Optional[Union[Type[nn.GELU], Type[nn.ReLU]]] = nn.ReLU,
    ) -> None:
        super().__init__()
        self.num_neighbors = num_neighbors
        self.use_skip = use_skip
        if strategy not in ["interpolate", "map"]:
            raise ValueError(f"Invalid upsampling strategy: {strategy}.")
        self.strategy = strategy

        self.feature_projection = nn.Sequential(
            OrderedDict([("linear_layer", nn.Linear(input_dim, output_dim, bias=False))])
        )
        if norm_layer is not None:
            self.feature_projection.add_module("norm_layer", norm_layer(output_dim))
        if activation_layer is not None:
            self.feature_projection.add_module("activation_layer", activation_layer())

        if use_skip:
            self.skip_connection_projection = nn.Sequential(
                OrderedDict([("linear_layer", nn.Linear(skip_dim, output_dim, bias=False))])
            )
            if norm_layer is not None:
                self.skip_connection_projection.add_module("norm_layer", norm_layer(output_dim))
            if activation_layer is not None:
                self.skip_connection_projection.add_module("activation_layer", activation_layer())

    def forward(
        self,
        features: torch.Tensor,
        skip_features: torch.Tensor,
        *,
        coords: Optional[torch.Tensor] = None,
        batch_indices: Optional[torch.Tensor] = None,
        point_cloud_sizes: Optional[torch.Tensor] = None,
        skip_coords: Optional[torch.Tensor] = None,
        skip_batch_indices: Optional[torch.Tensor] = None,
        skip_point_cloud_sizes: Optional[torch.Tensor] = None,
        voxel_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Forward pass of the unpooling layer.

        Args:
            coords: Input coordinates.
            features: Input features.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points in each point cloud in the batch before upsampling.
            skip_coords: Skip coordinates.
            skip_features: Skip features.
            skip_batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            skip_point_cloud_sizes: Number of points in each point cloud in the batch after upsampling.
            voxel_indices: Indices indicating to which voxel of the upsampled point cloud each point belongs.
            Defaults to `None`.

        Returns:
            Upsampled features.

        Raises:
            ValueError: If required input for feature interpolation is missing.

        Shape:
            - :code:`coords`: :math:`(N, 3)`
            - :code:`features`: :math:`(N, D)`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`skip_coords`: :math:`(N', 3)`
            - :code:`skip_features`: :math:`(N', D)`
            - :code:`skip_batch_indices`: :math:`(N')`
            - :code:`skip_point_cloud_sizes`: :math:`(B)`
            - :code:`voxel_indices`: :math:`(N')`
            - Output: :math:`(N', D')`

            | where
            |
            | :math:`N = \text{ number of points before upsampling}`
            | :math:`N' = \text{ number of points after upsampling}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`D' = \text{ number of skip feature channels}`
            | :math:`B = \text{ batch size}`

        """

        features = self.feature_projection(features)

        # strategy: 'map' | 'interpolate', default: 'map'
        if self.strategy == "map" and voxel_indices is not None:
            # 1. Project the features to output feature dimension
            # 2. Select the features of the point located in the same grid cell
            features = features[voxel_indices]
        else:
            if any(
                tensor is None
                for tensor in [
                    coords,
                    batch_indices,
                    point_cloud_sizes,
                    skip_coords,
                    skip_batch_indices,
                    skip_point_cloud_sizes,
                ]
            ):
                raise ValueError("Missing input for feature interpolation.")
            coords = cast(torch.Tensor, coords)
            batch_indices = cast(torch.Tensor, batch_indices)
            point_cloud_sizes = cast(torch.Tensor, point_cloud_sizes)
            skip_coords = cast(torch.Tensor, skip_coords)
            skip_batch_indices = cast(torch.Tensor, skip_batch_indices)
            skip_point_cloud_sizes = cast(torch.Tensor, skip_point_cloud_sizes)
            # 1. Project the features to output feature dimension
            # 2. Interpolate the features to the points, features: (N, D')
            features = interpolate_features(
                coords,
                skip_coords,
                batch_indices,
                skip_batch_indices,
                point_cloud_sizes,
                skip_point_cloud_sizes,
                features,
                self.num_neighbors,
            )
        # 3. Add the skip connection
        if self.use_skip:
            features = features + self.skip_connection_projection(skip_features)  # (N, D')

        return features
