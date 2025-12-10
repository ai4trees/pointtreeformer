"""Binary Dice loss."""

__all__ = ["BinaryDiceLoss"]

import torch


class BinaryDiceLoss(torch.nn.Module):
    r"""
    Binary Dice loss. The Dice loss is defined as:

    .. math::
        1 - \frac{2 * \sum_{n=1}^N \hat{y}_{n} \cdot y_{n} + \epsilon}{\sum_{n=1}^N \hat{y}_{n} + \sum_{n=1}^N y_{n} +
        \epsilon}

    The element-wise product of inputs and targets in the numerator measures the intersection between predicted and
    target masks, and :math:`\epsilon` is a small constant to avoid division by zero.

    Args:
        apply_sigmoid: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the sigmoid function. Defaults to :code:`True`.
        epsilon: Laplacian smoothing term to avoid divisions by zero.

    Attributes:
        apply_softmax: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the sigmoid function.
        epsilon: Laplacian smoothing term to avoid divisions by zero.
    """

    def __init__(self, apply_sigmoid: bool = True, epsilon: float = 1e-8):
        super().__init__()
        self.apply_sigmoid = apply_sigmoid
        self.epsilon = epsilon

    def forward(self, prediction: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        r"""Compute the Dice loss between predicted and target masks.

        Args:
            prediction: The prediction tensor. If :code:`self.apply_sigmoid` is `True`, each element is expected to be a
                raw logit value. Otherwise, each element is expected to be a probability.
            target: The target tensor, where each element is a binary class index (either 0 or 1).

        Returns:
            Loss value.

        Shape:
            - | :code:`prediction`: :math:`(..., N)`
            - | :code:`target`: :math:`(..., N)`
            - | Output: Scalar.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
        """

        if self.apply_sigmoid:
            prediction = prediction.sigmoid()

        numerator = 2 * (prediction * targets).sum(-1)
        denominator = prediction.sum(-1) + targets.sum(-1)
        loss = 1 - (numerator + self.epsilon) / (denominator + self.epsilon)

        return loss.mean()
