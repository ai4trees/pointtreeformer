"""Tests for pointtorch_dev.losses.semantic_segmentation.loss_class_weights."""

import numpy as np
import numpy.typing as npt
import torch

import pytest

from pointtorch_dev.losses.semantic_segmentation import loss_class_weights


class TestLossWeighting:
    """Tests for pointtorch_dev.losses.semantic_segmentation.loss_class_weights."""

    @pytest.fixture
    def class_distribution(self) -> npt.NDArray:
        return np.array([2, 8])

    @pytest.fixture
    def class_samples_unweighted(self) -> torch.Tensor:
        return torch.concat([torch.zeros(10), torch.ones(40)], dim=0)

    @pytest.fixture
    def class_samples_square_root(self) -> torch.Tensor:
        return torch.concat([torch.zeros(10), torch.ones(20)], dim=0)

    @pytest.fixture
    def class_samples_linear(self) -> torch.Tensor:
        return torch.concat([torch.zeros(15), torch.ones(15)], dim=0)

    def test_unscaled_class_weights(self, class_distribution: npt.NDArray):

        class_weight = loss_class_weights("unweighted", class_distribution)

        assert class_weight is None

    def test_linear_class_weights(self, class_distribution: npt.NDArray, class_samples_unweighted: torch.Tensor):

        class_weight = loss_class_weights("linear", class_distribution, sampling_weight="unweighted")

        assert (class_samples_unweighted == 0).sum() * class_weight[0] == (
            class_samples_unweighted == 1
        ).sum() * class_weight[1]
        sum_of_weights = (
            (class_samples_unweighted == 0).sum() * class_weight[0]
            + (class_samples_unweighted == 1).sum() * class_weight[1]
        ).item()
        assert sum_of_weights == pytest.approx(len(class_samples_unweighted))

    def test_square_root_class_weights(self, class_distribution: npt.NDArray, class_samples_unweighted: torch.Tensor):

        class_weight = loss_class_weights("square_root", class_distribution, sampling_weight="unweighted")

        assert ((class_samples_unweighted == 0).sum() * class_weight[0] * np.sqrt(4)).item() == pytest.approx(
            ((class_samples_unweighted == 1).sum() * class_weight[1]).item()
        )

        sum_of_weights = (
            (class_samples_unweighted == 0).sum() * class_weight[0]
            + (class_samples_unweighted == 1).sum() * class_weight[1]
        ).item()
        assert len(class_samples_unweighted) == pytest.approx(sum_of_weights)

    def test_square_root_sampling_weight(
        self, class_distribution: npt.NDArray, class_samples_square_root: torch.Tensor
    ):
        class_weight = loss_class_weights("linear", class_distribution, sampling_weight="square_root")

        assert (class_samples_square_root == 0).sum() * class_weight[0] == (
            class_samples_square_root == 1
        ).sum() * class_weight[1]
        sum_of_weights = (
            (class_samples_square_root == 0).sum() * class_weight[0]
            + (class_samples_square_root == 1).sum() * class_weight[1]
        ).item()
        assert sum_of_weights == pytest.approx(len(class_samples_square_root))

    def test_linear_sampling_weight(self, class_distribution: npt.NDArray, class_samples_linear: torch.Tensor):
        class_weight = loss_class_weights("linear", class_distribution, sampling_weight="linear")

        assert (class_samples_linear == 0).sum() * class_weight[0] == (class_samples_linear == 1).sum() * class_weight[
            1
        ]
        sum_of_weights = (
            (class_samples_linear == 0).sum() * class_weight[0] + (class_samples_linear == 1).sum() * class_weight[1]
        ).item()
        assert sum_of_weights == pytest.approx(len(class_samples_linear))

    @pytest.mark.parametrize("weight", ("unweighted", "linear", "square_root"))
    def test_class_without_samples(self, weight: str):
        class_distribution = np.array([10, 0])
        class_weight = loss_class_weights(weight, class_distribution)

        if weight == "unweighted":
            assert class_weight is None
        else:
            # assert False
            expected_class_weight = np.array([1, 0], dtype=np.float64)

            np.testing.assert_array_equal(expected_class_weight, class_weight)

    def test_invalid_weight(self, class_distribution: npt.NDArray):
        with pytest.raises(ValueError):
            loss_class_weights("invalid", class_distribution)

    def test_invalid_sampling_weight(self, class_distribution: npt.NDArray):
        with pytest.raises(ValueError):
            loss_class_weights("linear", class_distribution, sampling_weight="invalid")
