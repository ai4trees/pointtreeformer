"""Self attention layer."""

__all__ = ["SelfAttentionLayer"]

from typing import List, Sequence

import torch
from torch import nn


class SelfAttentionLayer(nn.Module):
    """Self attention layer.

    Args:
        feature_dim: Number of input and output dimensions.
        num_heads: Number of attention heads.
        p_dropout: Dropout rate. Defaults to 0.
    """

    def __init__(self, feature_dim: int, num_heads: int, *, p_dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(feature_dim, num_heads, dropout=p_dropout, batch_first=True)
        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(p_dropout)

    def forward(self, x: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        r"""Forward pass.

        Args:
            x: Input features.
        Returns:
            Transformed features.
        Shape:
            - :code:`x`: List of length :math:`(B)` where each element has shape :math:`(N, D)`
            - Output: List of length :math:`(B)` where each element has shape :math:`(N, D)`
            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of points in the i-th batch item
            | :math:`D` = number of feature channels
        """
        out = []
        for y in x:
            z, _ = self.attn(y, y, y, need_weights=False)
            z = self.dropout(z) + y
            z = self.norm(z)
            out.append(z)
        return out
