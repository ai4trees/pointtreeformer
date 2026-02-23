"""Calculation of sampling weights."""

__all__ = ["sampling_class_weights"]

from typing import Literal

import numpy as np
import numpy.typing as npt


def sampling_class_weights(
    weight: Literal["unweighted", "linear", "square_root"],
    class_counts: npt.NDArray,
) -> npt.NDArray:
    """
    Computes sampling weights that can be used to balance the class distribution of sampled data.

    Args:
        weight: Weighting scheme to apply: `"unweighted"` | `"linear"` | `"square_root"`. `"unweighted"`: Every class
            receives equal weight. `"linear"`: The sampling weight is proportional to the inverse class frequencies.
            `"square_root"`: The sampling weight is proportional to the square roots of the inverse class frequencies.
            For :code:`"linear"` and :code:`"square_root"` the weight of classes without any sample is set to zero.
        class_counts: Array containing the number of points for each class.

    Returns:
        Array containing the sampling weights.

    Raises:
        ValueError: If an invalid weight is specified.
    """

    if weight == "unweighted":
        class_weights = np.ones(len(class_counts), dtype=np.float64)
    else:
        class_distribution = class_counts / class_counts.sum()
        if weight == "linear":
            weighted_class_counts = class_distribution
        elif weight == "square_root":
            weighted_class_counts = np.sqrt(class_distribution)
        else:
            raise ValueError(f"Invalid weight: {weight}.")

        class_weights = np.divide(
            1.0,
            weighted_class_counts,
            out=np.full_like(class_distribution, fill_value=0, dtype=np.float64),
            where=class_distribution > 0,
        )

    return class_weights
