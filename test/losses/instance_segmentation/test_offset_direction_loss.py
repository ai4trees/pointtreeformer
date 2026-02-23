"""Tests for pointtorch.losses.instance_segmentation.OffsetDirectionLoss."""

from typing import Literal

import numpy as np
import pytest
import torch

from pointtorch_dev.losses.instance_segmentation import OffsetDirectionLoss


class TestOffsetDirectionLossLoss:
    """Tests for pointtorch.losses.instance_segmentation.OffsetDirectionLoss."""

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_minimum_loss(self, reduction: Literal["none", "mean", "sum"], device: str):
        loss_fn = OffsetDirectionLoss(epsilon=0, reduction=reduction)
        prediction = torch.tensor([[0, 3, 0], [2, 2, 0]], device=device, dtype=torch.double)
        target = torch.tensor([[0, 1, 0], [1, 1, 0]], device=device, dtype=torch.double)

        loss = loss_fn(prediction, target)
        if reduction == "none":
            expected_loss = torch.tensor([-1, -1], dtype=torch.double)
        elif reduction == "sum":
            expected_loss = torch.tensor([-2], dtype=torch.double)
        else:
            expected_loss = torch.tensor([-1], dtype=torch.double)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_non_zero_loss(self, reduction: Literal["none", "mean", "sum"], device: str):
        loss_fn = OffsetDirectionLoss(reduction=reduction)
        prediction = torch.tensor([[1, 0, 0], [1, 1, 0]], device=device, dtype=torch.double)
        target = torch.tensor([[0, 1, 0], [1, 0, 0]], device=device, dtype=torch.double)

        loss = loss_fn(prediction, target)

        expected_loss = torch.tensor([0, -np.cos(np.pi / 4)], dtype=torch.double)

        if reduction == "mean":
            expected_loss = expected_loss.mean()
        elif reduction == "sum":
            expected_loss = expected_loss.sum()

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    def test_value_error_on_invalid_reduction(self):
        with pytest.raises(ValueError):
            OffsetDirectionLoss(reduction="invalid")

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_with_mask(self, device: str):
        loss_fn = OffsetDirectionLoss(reduction="mean")
        prediction = torch.tensor([[0, 1, 0], [1.0, 1.0, 1.0], [1, 0, 0]], device=device)
        target = torch.tensor([[1, 0, 0], [5.0, 3.0, 2.0], [2, 0, 0]], device=device)
        mask = torch.tensor([True, False, True], device=device)

        loss = loss_fn(prediction, target, mask=mask)
        expected_loss = torch.tensor(-0.5)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_no_instances(self, device: str):
        loss_fn = OffsetDirectionLoss(reduction="mean")

        prediction = torch.tensor([[-1, 0, 0], [1, 2, 3], [1, 1, 1], [1, 0, 0]], device=device, dtype=torch.float)
        target = torch.tensor(
            [[-1, -1, -1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]], device=device, dtype=torch.float
        )

        loss = loss_fn(prediction, target, mask=torch.zeros(len(target), dtype=torch.bool, device=device))

        expected_loss = torch.tensor(-1)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_empty_input(self, device: str):
        loss_fn = OffsetDirectionLoss(reduction="mean")
        prediction = torch.tensor([], device=device)
        target = torch.tensor([], device=device)
        batch_indices = torch.tensor([], device=device, dtype=torch.long)

        loss = loss_fn(prediction, target, batch_indices)
        expected_loss = torch.tensor(-1)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())
