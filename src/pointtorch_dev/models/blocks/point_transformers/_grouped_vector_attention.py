"""Grouped Vector Attention Module."""

__all__ = ["GroupedLinear", "GroupedVectorAttentionV1", "GroupedVectorAttentionV2"]

from collections import OrderedDict
from math import sqrt
from typing import Optional

import torch
from torch import nn

from .._batch_norm import BatchNorm
from .utils import gather_neighbor_coords, gather_neighbor_features


class GroupedLinear(nn.Module):
    r"""
    A grouped linear layer that applies a linear transformation to the input tensor, where the weight matrix is
    divided into groups. The input tensor is reshaped into a tensor with shape :math:`(..., G, D // G)`,
    where :math:`G` is the number of groups and :math:`D` is the number of input feature channels. The weight matrix is
    a tensor with shape :math:`(1, D)`, and each element in the weight matrix is multiplied by the corresponding
    element in the input tensor. The output tensor is obtained by summing the elements in each group.

    Args:
        in_features: Number of input features.
        groups: Number of groups to divide the weight matrix into. Must be a divisor of :code:`in_features`.
        dtype: Data type of the weight tensor. If None, uses the default data type. Defaults to :code:`None`.

    Raises:
        ValueError: ValueError: If :code:`groups` is not a divider of :code:`in_features`.
    """

    def __init__(self, in_features: int, groups: int, dtype: Optional[torch.dtype] = None) -> None:
        super().__init__()
        if in_features % groups != 0:
            raise ValueError(
                "The number of groups in a grouped linear layer must be a divider of the number of input features."
            )
        self.in_features = in_features
        self.groups = groups
        self.weight = nn.Parameter(torch.empty((1, in_features), dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self, relu_slope: float = 5.0) -> None:
        r"""
        Reset the parameters of the grouped linear layer. This method initializes the weight matrix using the
        Kaiming uniform initialization method.

        Args:
            relu_slope: The negative slope of the ReLU used after this layer (only used with `'leaky_relu'`).
                Defaults to `5.0`.
        """
        nn.init.kaiming_uniform_(self.weight, a=sqrt(relu_slope))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Forward pass of the grouped linear layer.

        Args:
            x: Input tensor.

        Returns:
            Output tensor. Only one feature channel per group is provided.

        Shape:
            - :code:`x`: :math:`(N, ..., D)`
            - Output: :math:`(N, ..., G)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`G = \text{ number of groups}`
        """
        x = x * self.weight  # (N, ..., D)
        x = x.reshape(list(x.shape[:-1]) + [self.groups, x.shape[-1] // self.groups])  # (N, ..., G, G // D)
        return x.sum(-1)  # shape (N, ..., G)

    def __repr__(self) -> str:
        r"""
        Returns:
            String representation of the grouped linear layer.
        """
        return f"in_features={self.in_features}, groups={self.groups}"


class GroupedVectorAttentionV1(nn.Module):
    r"""
    Grouped Vector Attention (GVA) module is a generalized formulation of Vector Attention (VA) and Multi-Head
    Self-Attention (MSA), and it overcomes the performance limitations of vector attention by introducing attention
    groups. In GVA, the channels of the value vector are divided into `G` groups, and the weight encoding layer outputs
    a grouped attention vector with :math:`G` channels instead of :math:`C` channels. Channels of the value vector
    within the same attention group share the same scalar attention weight from the grouped attention vector.
    GroupedVectorAttentionV1 implements the GVA used by the Point Transformer, although it was not described in the
    original paper and was presumably later added by the authors.

    Args:
        feature_dim: Number of input and output feature channels.
        groups: Number of groups for grouped vector attention.

    Raises:
        ValueError: If :code:`groups` is not a divider of :code:`feature_dim`.
    """

    def __init__(self, feature_dim: int, groups: int):
        super().__init__()
        self.feature_dim = feature_dim
        self.groups = groups
        if feature_dim % groups != 0:
            raise ValueError(
                "The number of groups in grouped vector attention must be a divider of the number of feature channels."
            )
        self.linear_q = nn.Linear(feature_dim, feature_dim)
        self.linear_k = nn.Linear(feature_dim, feature_dim)
        self.linear_v = nn.Linear(feature_dim, feature_dim)
        self.linear_pos = nn.Sequential(
            OrderedDict(
                [
                    ("linear_1", nn.Linear(3, 3, bias=False)),
                    ("bn", BatchNorm(3)),
                    ("relu", nn.ReLU(inplace=True)),
                    ("linear_2", nn.Linear(3, feature_dim)),
                ]
            )
        )
        self.weight_encoding = nn.Sequential(
            OrderedDict(
                [
                    ("bn_1", BatchNorm(feature_dim)),
                    ("relu_1", nn.ReLU(inplace=True)),
                    ("linear_1", nn.Linear(feature_dim, groups)),
                    ("bn_2", BatchNorm(groups)),
                    ("relu_2", nn.ReLU(inplace=True)),
                    ("linear_2", nn.Linear(groups, groups)),
                ]
            )
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(
        self,
        coords: torch.Tensor,
        features: torch.Tensor,
        neighbor_indices: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Forward pass of Grouped Vector Attention (GVA) V1 module.

        Args:
            coords: Input coordinates.
            features: Input features.
            neighbor_indices: Indices of the neighbors of each point.

        Returns:
            Output features.

        Shape:
            - :code:`coords`: :math:`(N, 3)`
            - :code:`features`: :math:`(N, D)`
            - :code:`neighbor_indices`: :math:`(N, K)`
            - Output: :math:`(N, D)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`K = \text{ number of neighbors}`
        """
        query = self.linear_q(features)
        key = self.linear_k(features)
        value = self.linear_v(features)

        pos = gather_neighbor_coords(coords, neighbor_indices)
        key = gather_neighbor_features(key, neighbor_indices)
        value = gather_neighbor_features(value, neighbor_indices)

        relative_pos = self.linear_pos(pos)  # (N, K, D)

        relation_qk = key - query.unsqueeze(1)  # (N, K, D)
        relation_qk = relation_qk + relative_pos

        weight = self.weight_encoding(relation_qk)

        weight = self.softmax(weight)  # (N, K, D)
        n, num_neighbors, input_dim = value.shape
        features = value + relative_pos
        features = features.view(n, num_neighbors, self.groups, input_dim // self.groups)  # (N, K, G, D // G)
        features = features * weight.unsqueeze(-1)  # (N, K, G, D // G)
        features = features.sum(1).view(n, input_dim)  # (N, D)
        return features


class GroupedVectorAttentionV2(nn.Module):
    r"""
    Grouped Vector Attention (GVA) module is a generalized formulation of Vector Attention (VA) and Multi-Head
    Self-Attention (MSA), and it overcomes the performance limitations of vector attention by introducing attention
    groups. In GVA, the channels of the value vector are divided into :math:`G` groups, and the weight encoding layer
    outputs a grouped attention vector with :math:`G` channels instead of :math:`C` channels. Channels of the value
    vector within the same attention group share the same scalar attention weight from the grouped attention vector.
    GroupedVectorAttentionV2 implements the GVA used by the Point Transformer V2.

    Args:
        feature_dim: Number of input and output feature channels.
        groups: Number of groups for grouped vector attention.
        p_dropout: Dropout probability for attention weights. Defaults to `0`.
        value_bias: Whether to use a bias term in the linear layer computing the value vector. Defaults to :code:`True`.
        pos_encoding_multiplier: Whether to use positional encoding multiplier. Defaults to :code:`False`.
        pos_encoding_bias: Whether to add bias for positional encoding multiplier. Defaults to :code:`True`.
        use_grouped_linear: Whether to use grouped linear layer. Defaults to :code:`False`.

    Raises:
        ValueError: If :code:`groups` is not a divider of :code:`feature_dim`.
    """

    def __init__(
        self,
        feature_dim: int,
        groups: int,
        *,
        p_dropout: float = 0.0,
        value_bias: bool = True,
        pos_encoding_multiplier: bool = False,
        pos_encoding_bias: bool = True,
        use_grouped_linear: bool = False,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.groups = groups
        self.pos_encoding_multiplier = pos_encoding_multiplier
        self.pos_encoding_bias = pos_encoding_bias
        if feature_dim % groups != 0:
            raise ValueError(
                "The number of groups in grouped vector attention must be a divider of the number of feature channels."
            )

        self.linear_q = nn.Sequential(
            OrderedDict(
                [
                    ("linear", nn.Linear(self.feature_dim, self.feature_dim, bias=False)),
                    ("bn", BatchNorm(self.feature_dim)),
                    ("relu", nn.ReLU(inplace=True)),
                ]
            )
        )

        self.linear_k = nn.Sequential(
            OrderedDict(
                [
                    ("Linear", nn.Linear(self.feature_dim, self.feature_dim, bias=False)),
                    ("bn", BatchNorm(self.feature_dim)),
                    ("relu", nn.ReLU(inplace=True)),
                ]
            )
        )

        self.linear_v = nn.Linear(self.feature_dim, self.feature_dim, bias=value_bias)

        if self.pos_encoding_multiplier:
            self.linear_pos_multiplier = nn.Sequential(
                OrderedDict(
                    [
                        ("linear_1", nn.Linear(3, self.feature_dim, bias=False)),
                        ("bn", BatchNorm(self.feature_dim)),
                        ("relu", nn.ReLU(inplace=True)),
                        ("linear_2", nn.Linear(self.feature_dim, self.feature_dim)),
                    ]
                )
            )

        if self.pos_encoding_bias:
            self.linear_pos_bias = nn.Sequential(
                OrderedDict(
                    [
                        ("linear_1", nn.Linear(3, self.feature_dim, bias=False)),
                        ("bn", BatchNorm(self.feature_dim)),
                        ("relu", nn.ReLU(inplace=True)),
                        ("linear_2", nn.Linear(self.feature_dim, self.feature_dim)),
                    ]
                )
            )

        if use_grouped_linear:
            self.weight_encoding = nn.Sequential(
                OrderedDict(
                    [
                        ("grouped_linear", GroupedLinear(self.feature_dim, self.groups)),
                        ("bn", BatchNorm(self.groups)),
                        ("relu", nn.ReLU(inplace=True)),
                        ("linear", nn.Linear(self.groups, self.groups)),
                    ]
                )
            )
        else:
            self.weight_encoding = nn.Sequential(
                OrderedDict(
                    [
                        ("linear_1", nn.Linear(self.feature_dim, self.groups, bias=False)),
                        ("bn", BatchNorm(self.groups)),
                        ("relu", nn.ReLU(inplace=True)),
                        ("linear_2", nn.Linear(self.groups, self.groups)),
                    ]
                )
            )

        self.softmax = nn.Softmax(dim=1)
        self.dropout = nn.Dropout(p_dropout)

    def forward(
        self,
        coords: torch.Tensor,
        features: torch.Tensor,
        neighbor_indices: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Forward pass of Grouped Vector Attention (GVA) V2 module.

        Args:
            coords: Input coordinates.
            features: Input features.
            neighbor_indices: Indices of the neighbors of each point.

        Returns:
            Output features.

        Shape:
            - :code:`coords`: :math:`(N, 3)`
            - :code:`features`: :math:`(N, D)`
            - :code:`neighbor_indices`: :math:`(N, K)`
            - Output: :math:`(N, D)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`K = \text{ number of neighbors}`
        """
        # query, key, value: (N, D)
        query = self.linear_q(features)
        key = self.linear_k(features)
        value = self.linear_v(features)

        pos = gather_neighbor_coords(coords, neighbor_indices)  # (N, k, 3)
        key = gather_neighbor_features(key, neighbor_indices)  # (N, k, D)
        value = gather_neighbor_features(value, neighbor_indices)  # (N, k, D)

        relation_qk = key - query.unsqueeze(1)  # (N, K, D)

        # pem: (N, K, D)
        if self.pos_encoding_multiplier:
            pem = self.linear_pos_multiplier(pos)
            relation_qk = relation_qk * pem

        # peb: (N, K, D)
        if self.pos_encoding_bias:
            peb = self.linear_pos_bias(pos)
            relation_qk = relation_qk + peb
            value = value + peb

        weight = self.weight_encoding(relation_qk)  # (N, K, G)
        weight = self.dropout(self.softmax(weight))  # (N, K, G)

        invalid_neighbor_index = len(coords)
        mask = neighbor_indices != invalid_neighbor_index
        weight = torch.einsum("n s g, n s -> n s g", weight, mask)  # (N, K, G)

        # value: (N, K, G, D / G)
        k = key.size(-2)
        value = value.reshape(-1, k, self.groups, self.feature_dim // self.groups)

        features = torch.einsum("n s g i, n s g -> n g i", value, weight)  # (N, G, D / G)
        features = features.reshape(-1, self.feature_dim)  # (N, D)

        return features
