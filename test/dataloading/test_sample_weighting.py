"""Tests for pointtorch_dev.dataloading.sampling_class_weights."""

import numpy as np
import pytest

from pointtorch_dev.dataloading import sampling_class_weights


class TestSampleWeighting:
    """Tests for pointtorch_dev.dataloading.sampling_class_weights."""

    def test_unweighted(self):
        num_classes = 10
        class_weights = sampling_class_weights("unweighted", np.random.randint(0, 100, num_classes))

        np.testing.assert_array_equal(np.ones(num_classes, dtype=np.float64), class_weights)

    def test_linear(self):
        class_counts = np.array([10, 20, 0], dtype=np.int64)
        expected_class_weights = np.array([1, 0.5, 0], dtype=np.float64)

        class_weights = sampling_class_weights("linear", class_counts)

        np.testing.assert_almost_equal(
            expected_class_weights / expected_class_weights.sum(), class_weights / class_weights.sum()
        )

    def test_square_root(self):
        class_counts = np.array([9, 16, 0], dtype=np.int64)
        expected_class_weights = np.array([1 / 3, 1 / 4, 0], dtype=np.float64)

        class_weights = sampling_class_weights("square_root", class_counts)

        np.testing.assert_almost_equal(
            expected_class_weights / expected_class_weights.sum(), class_weights / class_weights.sum()
        )

    def test_invalid_weight(self):
        with pytest.raises(ValueError):
            sampling_class_weights("invalid_weight", class_counts=np.ones(2, dtype=np.int64))
