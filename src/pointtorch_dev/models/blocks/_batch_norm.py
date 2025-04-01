"""Batch normalization module."""

__all__ = ["BatchNorm"]

import torch
from torch import nn
from torch.nn.parameter import Parameter


class BatchNorm(nn.Module):
    r"""
    Batch normalization block. If network does not use batch normalization, a learnable bias is created instead.

    Args:
        input_dim: Number of input feature channels.
        use_batch_normalization: Whether batch normalization is to be used. Defaults to :code:`True`.
        eps: Epsiolon value added to the denominator for numerical stability. Defaults to :code:`1e-05`.
        momentum: Batch normalization momentum. Defaults to 0.1.
        track_running_stats: When set to :code:`True`, the batch normalization module tracks the running mean and
            variance during training. In this case, statistics of the current batch are used for normalization during
            training, while the mean and variance tracked from the training set are used for batch normalization during
            inference. When set to :code:`False`, statistics of the current batch are used for normalization during both
            training and inference. For more details, see the
            `PyTorch documentation<https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html>`__. Defaults to
            :code:`True`. When training and inference data differs strongly, setting it to :code:`False` is more robust.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        input_dim: int,
        use_batch_normalization: bool = True,
        eps: float = 1e-05,
        momentum: float = 0.1,
        track_running_stats: bool = True,
    ) -> None:

        super().__init__()
        self.input_dim = input_dim
        self.momentum = momentum
        self.use_batch_normalization = use_batch_normalization
        if self.use_batch_normalization:
            self.batch_norm = nn.BatchNorm1d(
                input_dim,
                eps=eps,
                momentum=momentum,
                track_running_stats=track_running_stats,
            )
        else:
            self.bias = Parameter(torch.zeros(input_dim, dtype=torch.float32), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""
        Resets parameters.
        """

        if not self.use_batch_normalization:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Forward pass of batch normalization block.

        Args:
            x: Input tensor.

        Returns:
            Normalized output.

        Raises:
            ValueError: If :code:`x` does not have dimension 2 or 3.

        Shape:
            - :code:`x`: :math:`(N, D)` or :math:`(N, K, D)`
            - Output: :math:`(N, D)` or :math:`(N, K, D)` (same as input)

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`K = \text{ number of neighbors}`
            | :math:`D = \text{ number of feature channels}`
        """

        if self.use_batch_normalization:
            if x.dim() == 2:
                return self.batch_norm(x)
            if x.dim() == 3:
                # (N, K, D) -> (N, D, K)
                x = x.transpose(1, 2)
                # (N, D, K)
                output = self.batch_norm(x)
                # (N, D, K) -> (N, K, D)
                return output.transpose(1, 2)

            raise ValueError(f"Input dimension of batch normalization block should be 2 or 3, got {x.dim()}.")

        return x + self.bias

    def __repr__(self) -> str:
        """
        Returns:
            A string representation of the BatchNorm layer.
        """
        return (
            f"BatchNormBlock(in_feat: {self.input_dim}, momentum: {self.momentum}, only_bias: "
            + "{str(not self.use_batch_normalization)})"
        )
