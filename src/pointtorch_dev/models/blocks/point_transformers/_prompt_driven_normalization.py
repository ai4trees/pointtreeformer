"""Prompt-driven normalization (PDNorm) module of the PointTransformerV3 architecture."""

__all__ = ["PDNorm"]

from typing import Optional, Tuple, Type, Union

import torch
from torch import nn


class PDNorm(nn.Module):
    r"""
    Prompt-driven normalization (PDNorm) module. This module applies normalization to the features of a point cloud
    based on the given conditions. It supports decoupled normalization where a separate normalization layer is used
    for each condition, and adaptive normalization where the normalization parameters are modulated based on the
    context.

    Args:
        feature_dim: Number of input feature channels.
        norm_layer: Normalization layer to be used.
        context_dim: Number of context channels for adaptive modulation. Defaults to 256.
        conditions: Conditions for decoupled normalization. It is recommended to use the names of the input datasets
            as conditions to allow dataset specific learning. Defaults to an empty tuple.
        decouple: Whether to use decoupled normalization. Defaults to :code:`True`.
        adaptive: Whether to use adaptive normalization. Defaults to :code:`False`.
    """

    def __init__(
        self,
        feature_dim: int,
        norm_layer: Type[torch.nn.Module],
        *,
        context_dim: int = 256,
        conditions: Tuple[str, ...] = (),
        decouple: bool = True,
        adaptive: bool = False,
    ):
        super().__init__()
        self.conditions = conditions
        self.decouple = decouple
        self.adaptive = adaptive
        self.norm: Union[nn.Module, nn.ModuleList]
        if self.decouple:
            self.norm = nn.ModuleList([norm_layer(feature_dim) for _ in conditions])
        else:
            self.norm = norm_layer(feature_dim)
        if self.adaptive:
            self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(context_dim, 2 * feature_dim, bias=True))

    def forward(
        self,
        features: torch.Tensor,
        condition: str,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Forward pass of the PDNorm module.

        This method applies the normalization to the features of the input points based on the provided condition.
        If decoupled normalization is enabled, a separate normalization layer is used for each condition.
        If adaptive normalization is enabled, the normalization parameters are modulated based on :code:`context`.

        Args:
            features: Input features.
            condition: A string representing the condition based on which the normalization is applied. It is
                recommended to use the name of the current datasets as the condition to allow dataset specific learning.
            context: A tensor representing the context for adaptive normalization. This is required if
                adaptive normalization is enabled.

        Returns:
            Normalized features of the same shape as the input features.

        Raises:
            KeyError: If decoupled normalization is enabled and :code:`condition` is not supported.
            ValueError: If adaptive normalization is enabled and :code:`context` is not provided.

        Shape:
            - :code:`features`: :math:`(N, D)`
            - :code:`context`: :math:`(N, C)`
            - Output: :math:`(N, D)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`C = \text{ number of context channels for adaptive modulation}`
        """
        if self.decouple:
            if condition not in self.conditions:
                raise KeyError(f"Condition {condition} not supported.")
            norm = self.norm[self.conditions.index(condition)]  # type: ignore
        else:
            norm = self.norm
        features = norm(features)
        if self.adaptive:
            if context is None:
                raise ValueError("A context must be provided for adaptive normalization.")
            shift, scale = self.modulation(context).chunk(2, dim=1)
            features = features * (1.0 + scale) + shift

        return features
