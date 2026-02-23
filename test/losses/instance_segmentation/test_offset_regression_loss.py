"""Tests for pointtorch.losses.instance_segmentation.OffsetRegressionLoss."""

from typing import Literal

import numpy as np
import pytest
import torch

from pointtorch_dev.losses.instance_segmentation import OffsetRegressionLoss


class TestOffsetRegressionLoss:
    """Tests for pointtorch.losses.instance_segmentation.OffsetRegressionLoss."""

    @pytest.mark.parametrize("p", [1, 2])
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_minimum_loss(self, p: int, reduction: Literal["none", "mean", "sum"], device: str):
        loss_fn = OffsetRegressionLoss(p, reduction=reduction)
        prediction = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], device=device)
        target = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], device=device)

        loss = loss_fn(prediction, target)
        if reduction == "none":
            expected_loss = torch.tensor([0.0, 0.0])
        else:
            expected_loss = torch.tensor([0.0])
        np.testing.assert_array_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("p", [1, 2])
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_non_zero_loss(self, p: int, reduction: Literal["none", "mean", "sum"], device: str):
        loss_fn = OffsetRegressionLoss(p, reduction=reduction)
        prediction = torch.tensor([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]], device=device)
        target = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], device=device)

        loss = loss_fn(prediction, target)

        if p == 1:
            expected_loss = torch.tensor([3, 6], dtype=torch.float)
        else:
            expected_loss = torch.tensor([torch.sqrt(torch.tensor(3.0)), torch.sqrt(torch.tensor(12.0))])

        if reduction == "mean":
            expected_loss = expected_loss.mean()
        elif reduction == "sum":
            expected_loss = expected_loss.sum()

        np.testing.assert_array_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    def test_value_error_on_invalid_reduction(self):
        with pytest.raises(ValueError):
            OffsetRegressionLoss(p=1, reduction="invalid")

    @pytest.mark.parametrize("p", [1, 2])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_with_mask(self, p: int, device: str):
        loss_fn = OffsetRegressionLoss(p, reduction="mean")
        prediction = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], device=device)
        target = torch.tensor([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0], [1.0, 1.0, 1.0]], device=device)
        mask = torch.tensor([True, False, True], device=device)

        loss = loss_fn(prediction, target, mask=mask)
        if p == 1:
            expected_loss = torch.tensor(3.0)
        else:
            expected_loss = torch.sqrt(torch.tensor(3.0))
        np.testing.assert_array_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_no_instances(self, device: str):
        loss_fn = OffsetRegressionLoss(p=2, reduction="mean")

        prediction = torch.tensor([[-1, 0, 0], [1, 2, 3], [1, 1, 1], [1, 0, 0]], device=device, dtype=torch.float)
        target = torch.tensor(
            [[-1, -1, -1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]], device=device, dtype=torch.float
        )

        loss = loss_fn(prediction, target, mask=torch.zeros(len(target), dtype=torch.bool, device=device))

        expected_loss = torch.tensor(0)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_empty_input(self, device: str):
        loss_fn = OffsetRegressionLoss(p=2, reduction="mean")
        prediction = torch.tensor([], device=device)
        target = torch.tensor([], device=device)
        batch_indices = torch.tensor([], device=device, dtype=torch.long)

        loss = loss_fn(prediction, target, batch_indices)
        expected_loss = torch.tensor(0)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())
