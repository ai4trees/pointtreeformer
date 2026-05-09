"""Calculation of loss re-weighting values."""

__all__ = ["loss_class_weights"]

from typing import Optional

import numpy.typing as npt
from typing_extensions import Literal

import torch


def loss_class_weights(
    weight: Literal["unweighted", "linear", "square_root"],
    class_distribution: npt.NDArray,
    sampling_weight: Literal["unweighted", "linear", "square_root"] = "unweighted",
) -> Optional[torch.Tensor]:
    r"""
    Computes weights that can be used for rescaling the loss of each class. If the sampling of the model inputs
    from the dataset is also weighted, this can be specified using :code:`sampling_weight` parameter. If
    :code:`sampling_weight` is set, the expected class ratios after input sampling are used to compute loss re-scaling
    weights.

    Args:
        weight: Weighting scheme to apply: `"unweighted"` | `"linear"` | `"square_root"`. `"unweighted"`: No rescaling
            is applied to the loss. `"linear"`: The loss is rescaled proportionally to the inverse class frequencies.
            E.g., if the proportion between two classes is 1:4 in the sampled model inputs, the loss of the first class
            is weighted four times higher than the loss of the second class. `"square_root"`: The loss is rescaled
            proportionally to the square roots of the inverse class frequencies. E.g., if the proportion between two
            classes is 1:4 in the sampled model inputs, the loss of the first class is weighted two times higher than
            the loss of the second class. For :code:`"linear"` and :code:`"square_root"` the weight of classes without
            any sample is set to zero.
        class_distribution: Array containing the frequency of each class. Must not be normalized.
        sampling_weight: Weighting scheme used for sampling of model inputs. Should be set if :code:`class_distribution`
            corresponds to the raw class frequencies as they are before model inputs are sampled from the training set.
            If :code:`sampling_weight` is provided, the adjusted class distribution after model input sampling is
            computed internally and the loss weights are computed based on the adjusted class distribution. Defaults to
            :code:`unweighted`.

    Returns: `None` if `weight`, is set to `"unweighted"`. Otherwise a tensor containing the class weights is returned.

    Raises: :code:`ValueError` if :code:`weight` or :code:`sampling_weight` are set to invalid values.

    Shape:
        - Output: :math:`(C)`.

            | where
            |
            | :math:`C = \text{ number of classes}`
    """

    if weight == "unweighted":
        return None

    # frequency of each class in the training data
    class_distribution_tensor = torch.from_numpy(class_distribution).float()
    samples_total = class_distribution_tensor.sum()

    # compute expected class ratios after sampling of model inputs
    if sampling_weight == "unweighted":
        sampling_weights = torch.ones(len(class_distribution_tensor), dtype=torch.float)
    elif sampling_weight == "linear":
        sampling_weights = 1 / class_distribution_tensor
    elif sampling_weight == "square_root":
        sampling_weights = torch.sqrt(1 / class_distribution_tensor)
    else:
        raise ValueError(f"Invalid sampling weight: {sampling_weight}.")

    if sampling_weight != "unweighted":
        sampling_weights[class_distribution_tensor == 0] = 0

    sampling_weights = sampling_weights * samples_total / (sampling_weights * class_distribution_tensor).sum()
    adjusted_class_distribution = class_distribution_tensor * sampling_weights

    # compute loss weights based on the expected class ratios
    class_weights = torch.where(
        adjusted_class_distribution > 0, 1 / adjusted_class_distribution, torch.zeros((1,), dtype=torch.float)
    )
    samples_total = adjusted_class_distribution.sum()
    if weight == "linear":
        loss_class_weight = class_weights
    elif weight == "square_root":
        loss_class_weight = torch.sqrt(class_weights)
    else:
        raise ValueError(f"Invalid weight: {weight}.")

    # rescale weights so that the sum of the weights of all points is equal to the number of points
    # this is done to ensure that the weighted loss has the same magnitude as the unweighted loss
    loss_class_weight = loss_class_weight * samples_total / (loss_class_weight * adjusted_class_distribution).sum()

    return loss_class_weight
