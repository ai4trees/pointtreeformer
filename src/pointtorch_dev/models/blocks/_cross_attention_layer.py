"""Cross attention layer."""

__all__ = ["CrossAttentionLayer"]

from typing import List, Optional, Sequence, Type, Tuple, Union

import torch
from torch import nn


class CrossAttentionLayer(nn.Module):
    """Cross attention layer.

    Args:
        feature_dim: Number of input and output feature channels.
        num_heads: Number of attention heads.
        p_dropout: Dropout rate. Defaults to :code:`0.0`.
        use_normalization: Whether to use layer or batch normalization. Defaults to :code:`False`.
        norm_fn: The function that should be used for normalizing the outputs of the attention layer. By default, layer
            normalization is used.
    """

    def __init__(
        self,
        feature_dim: int,
        num_heads: int,
        *,
        p_dropout: float = 0.0,
        use_normalization: bool = False,
        norm_fn: Type[nn.Module] = nn.LayerNorm,
    ):
        super().__init__()
        self.use_normalization = use_normalization
        self.multi_head_attention = nn.MultiheadAttention(feature_dim, num_heads, dropout=p_dropout, batch_first=True)
        self.norm = norm_fn(feature_dim)
        self.dropout = nn.Dropout(p_dropout)
        self.init_weights()

    def init_weights(self) -> None:
        """Initializes model weights."""

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        sources: Sequence[torch.Tensor],
        queries: Sequence[torch.Tensor],
        attn_masks: Optional[Union[List[torch.Tensor], Tuple[torch.Tensor]]] = None,
    ) -> List[torch.Tensor]:
        r"""Forward pass.

        Args:
            sources: Features of the input points.
            queries: Features of the queries.
            attn_masks: Masks preventing attention to certain positions.

        Returns:
            Output features obtained by the cross-attention operation.

        Shape:
            - :code:`sources`: List of length :math:`(B)` where each element has shape :math:`(N_i, D)`
            - :code:`queries`: List of length :math:`(B)` where each element has shape :math:`(Q_i, D)`
            - :code:`attn_masks`: List of length :math:`(B)` where each element has shape :math:`(Q_i, N_i)`
            - Output: List of length :math:`(B)` where each element has shape :math:`(Q_i, D)`
            | where
            |
            | :math:`B` = batch size
            | :math:`N_i` = number of source points in the i-th batch item
            | :math:`Q_i` = number of queries in the i-th batch item
            | :math:`D` = number of feature channels
        """

        outputs = []
        for batch_idx, source in enumerate(sources):
            key = value = source
            attn_mask = attn_masks[batch_idx] if attn_masks is not None else None
            output, _ = self.multi_head_attention(
                queries[batch_idx], key, value, attn_mask=attn_mask, need_weights=False
            )
            output = self.dropout(output)
            output = output + queries[batch_idx]
            if self.use_normalization:
                output = self.norm(output)
            outputs.append(output)

        return outputs
