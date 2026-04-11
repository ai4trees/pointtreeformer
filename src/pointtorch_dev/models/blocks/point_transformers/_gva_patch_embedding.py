"""GVA Patch Embedding Module."""

__all__ = ["GVAPatchEmbedding"]

from collections import OrderedDict
from typing import Any

import torch
from torch import nn

from .._batch_norm import BatchNorm
from ._transformer_blocks import BlockSequence


class GVAPatchEmbedding(nn.Module):
    r"""
    GVAPatchEmbedding module for Point Transformers. It performs patch embedding by projecting the input features into a
    higher-dimensional space, applying batch normalization and non-linearity, and then processing the patches through
    multiple layers using a BlockSequence module. It provides a way to extract meaningful representation from input data
    for further processing in a Point Transformer model.

    Args:
        num_layers: Number of grouped vector attention (GVA) blocks.
        input_dim: Number of input feature channels.
        output_dim: The number of output feature channels.
        groups: Number of groups for grouped vector attention.
        use_attention_v2: Whether to use Grouped Vector Attention V1 or Grouped Vector Attention V2.
        num_neighbors: Number of neighbors to consider for grouped vector attention. Defaults to 16.
        p_drop_path: Drop path probability for grouped vector attention. Defaults to 0.
        enable_checkpointing: Whether to enable checkpointing for the grouped vector attention module. Defaults to
            :code:`False`.
        attention_parameters: Parameters to be forwarded to the used attention type. Should be empty for Grouped
            Vector Attention V1 and can include :code:`p_dropout: float`, :code:`value_bias: bool`,
            :code:`pos_encoding_multiplier: bool`, :code:`pos_encoding_bias: bool`, and :code:`use_grouped_linear: bool`
            for Grouped Vector Attention V2.
    """

    def __init__(
        self,
        num_layers: int,
        input_dim: int,
        output_dim: int,
        groups: int,
        *,
        use_attention_v2: bool = False,
        num_neighbors: int = 16,
        enable_checkpointing: bool = False,
        p_drop_path: float = 0.0,
        **attention_parameters: Any,
    ) -> None:
        super().__init__()
        self.feature_projection = nn.Sequential(
            OrderedDict(
                [
                    ("linear", nn.Linear(input_dim, output_dim, bias=False)),
                    ("bn", BatchNorm(output_dim)),
                    ("relu", nn.ReLU(inplace=True)),
                ]
            )
        )

        self.blocks = BlockSequence(
            num_layers,
            output_dim,
            groups,
            use_attention_v2=use_attention_v2,
            num_neighbors=num_neighbors,
            p_drop_path=p_drop_path,
            enable_checkpointing=enable_checkpointing,
            **attention_parameters,
        )

    def forward(
        self,
        coords: torch.Tensor,
        features: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Forward pass of the patch embedding module.

        Args:
            coords: Input coordinates.
            features: Input features.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points in each point cloud in the batch.

        Returns:
            Embedded features.

        Shape:
            - :code:`coords`: :math:`(N, 3)`
            - :code:`features`: :math:`(N, D)`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - Output: :math:`(N, D)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`B = \text{ batch size}`
        """
        # Project the features to the output dimension
        features = self.feature_projection(features)  # (N, D')
        return self.blocks(coords, features, batch_indices, point_cloud_sizes)
