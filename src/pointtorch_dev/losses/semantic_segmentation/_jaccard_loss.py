"""Power Jaccard loss."""

__all__ = ["JaccardLoss"]

from typing import cast, Literal, Optional

import torch

from ._semantic_segmentation_loss import SemanticSegmentationLoss


class JaccardLoss(SemanticSegmentationLoss):
    r"""
    Implementation of Power Jaccard loss as proposed in the paper `David Duque-Arias, Santiago Velasco-Forero,
    Jean-Emmanuel Deschaud, Francois Goulette, Andres Serna, Etienne Decenciere, and Beatriz Marcotegui. "On Power
    Jaccard Losses for Semantic Segmentation." VISAPP 2021: 16th International Conference on Computer Vision Theory and
    Applications. 2021. <https://doi.org/10.5220/0010304005610568>`_

    It is defined as:

    .. math::
        JL = 1 - \frac{1}{C} \cdot \sum_{c=1}^C \frac{\sum_{b=1}^B \sum_{n=1}^N \hat{y}_{b,n,c} \cdot y_{b,n,c} +
        \epsilon}{\sum_{b=1}^B \sum_{n=1}^N \hat{y}_{b,n,c}^p + y_{b,n,c}^p - \hat{y}_{b,n,c} \cdot y_{b,n,c} +
        \epsilon}

    If :attr:`generalized` is set to `True`, the loss is similar to the Generalized Dice loss defined in the paper
    `Carole H. Sudre, Wenqi Li, Tom Vercauteren, Sebastien Ourselin, and M. Jorge Cardoso. "Generalised Dice Overlap as
    a Deep Learning Loss Function for Highly Unbalanced Segmentations" Deep Learning in Medical Image Analysis and
    Multimodal Learning for Clinical Decision Support. Springer, Cham, 2017. pp. 240-248.
    <https://doi.org/10.1007/978-3-319-67558-9_28>`_

    The generalized Jaccard loss implemented in this class is defined as:

    .. math::
        GJL = 1 - \frac{\sum_{c=1}^C \sum_{b=1}^B \sum_{n=1}^N \hat{y}_{bnc} \cdot y_{bnc}}
        {\sum_{c=1}^C \sum_{b=1}^B \sum_{n=1}^N \hat{y}_{b,n,c}^p + y_{b,n,c}^p - \hat{y}_{b,n,c} \cdot y_{b,n,c}}

    where
        - :math:`B = \text{ batch size}`
        - :math:`N = \text{ number of points per batch item}`
        - :math:`C = \text{ number of classes}`
        - :math:`p = \text{ power}`
        - :math:`\hat{y}_{b,n,c} = \text{ predicted class probability for point } b,n \text{ and class } c`
        - :math:`y_{b,n,c} = \text{ ground truth for point } b,n \text{ and class } c`
        - :math:`epsilon` = Laplacian smoothing term to avoid divisions by zero.

    Args:
        apply_softmax: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the softmax function. Defaults to `True`.
        epsilon: Laplacian smoothing term to avoid divisions by zero. Defaults to `1e-8`.
        generalized: Whether to use generalized Jaccard loss instead of Jaccard loss. Defaults to `False`.
        ignore_index: Specifies a target value that is ignored and does not contribute to the input gradient. Defaults
            to :code:`None`.
        label_smoothing: Amount of label smoothing. Label smoothing creates a probabilistic label tensor in which each
            class is given a uniform base probability, and the probability of the target class is reduced accordingly.
            Aiming to reduce overfitting, this technique was introduced in the paper `Cristian Szegedy, Vincent
            Vanhoucke, Sergey Ioffe, Jon Shlens, and Zbigniew Wojna. Rethinking the Inception Architecture for Computer
            Vision. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 2818 – 2826,
            2016. <https://doi.org/10.1109/CVPR.2016.308>`_ The label smoothing value must be a float between zero and
            one. Larger values mean that the label tensor is smoothed more strongly and becomes closer to a uniform
            distribution. A value of one means that the label tensor is transformed into a uniform distribution, which
            is usually not desirable.
        power: Power to be used for computing the Jaccard loss. Defaults to `1.0`.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes: `"none"` | `"mean"` |
            `"sum"`. Defaults to `mean`. `"none"`: No reduction is applied. `"mean"`: The mean of all loss values is
            computed. `"sum"`: The sum of all loss values is computed.
        weight: A rescaling weight given to each class. If given, has to be a Tensor of shape :math:`(C)`, where
            :math:`C = \text{ number of classes}`.

    Raises:
        ValueError: If :attr:`reduction` is set to a value other than `"none"`, `"mean"` or `"sum"`.

    Attributes:
        apply_softmax: Whether the predictions passed to the loss function are raw logits that have not yet been
            normalized by applying the softmax function.
        epsilon: Laplacian smoothing term to avoid divisions by zero.
        generalized: Whether to use generalized Jaccard loss instead of Jaccard loss.
        ignore_index: Target value that is ignored and does not contribute to the input gradient.
        label_smoothing: Amount of label smoothing.
        power: Power to be used for computing the Jaccard loss.
        reduction: Reduction to aggregate the loss values of a batch and multiple classes.
        weight: Rescaling weight given to each class.
    """

    def __init__(
        self,
        *,
        apply_softmax: bool = True,
        epsilon: float = 1e-8,
        generalized: bool = False,
        ignore_index: Optional[int] = None,
        label_smoothing: float = 0.0,
        power: float = 1.0,
        reduction: Literal["mean", "sum", "none"] = "mean",
        weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(
            apply_softmax=apply_softmax, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction=reduction
        )
        self.epsilon = epsilon
        self.power = power
        self.generalized = generalized

        self.register_buffer("weight", weight, persistent=False)

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, point_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""
        Computes the Power Jaccard loss.

        Args:
            prediction: The prediction tensor. If :attr:`self.apply_softmax` is `True`, each element is expected to be a
                raw logit value. Otherwise, each element is expected to be a class probability.
            target: The target tensor, where each element is a class index of integer type (label encoding).
            point_weight: Rescaling weight given to each point. Defaults to `None`, which means that the point-wise
                losses are not rescaled.
        Returns:
            Loss value.

        Shape:
            - :attr:`prediction`: :math:`(N, C)`
            - :attr:`target`: :math:`(N)`
            - :attr:`point_weight`: :math:`(N)`
            - Output: :math:`(C)` if :attr:`self.reduction` is `"none"` and :attr:`self.generalized` is `False`.
              Otherwise, scalar.

              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`C = \text{ number of classes}`
        """
        if self.ignore_index is not None:
            keep_mask = target != self.ignore_index
            target = target[keep_mask]
            prediction = prediction[keep_mask]
            if point_weight is not None:
                point_weight = point_weight[keep_mask]

        prediction = torch.nn.functional.softmax(prediction, dim=-1) if self.apply_softmax else prediction

        target = self.smooth_label(target, prediction.size(-1))

        # prediction and target now both have shape (N, C)
        # intersection and denominator both have shape (C)
        intersection = prediction * target  # shape (N, C)
        denominator = prediction**self.power + target**self.power  # shape (N, C)

        if point_weight is not None:
            intersection = intersection * point_weight.unsqueeze(-1)
            denominator = denominator * point_weight.unsqueeze(-1)

        intersection = intersection.sum(dim=0)
        denominator = denominator.sum(dim=0) - intersection

        if self.generalized:
            if self.weight is not None:
                intersection = cast(torch.Tensor, self.weight) * intersection
                denominator = cast(torch.Tensor, self.weight) * denominator

            return 1.0 - (intersection.sum() / denominator.sum())

        per_class_jaccard_loss = 1.0 - (intersection + self.epsilon) / (denominator + self.epsilon)

        if self.weight is not None:
            per_class_jaccard_loss = cast(torch.Tensor, self.weight) * per_class_jaccard_loss

        return self._reduce_loss(per_class_jaccard_loss)
