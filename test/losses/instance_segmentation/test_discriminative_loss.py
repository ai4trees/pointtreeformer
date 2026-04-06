"""Tests for pointtorch.losses.instance_segmentation.DiscriminativeLoss."""

from typing import Literal

import numpy as np
import pytest
import torch

from pointtorch_dev.losses.instance_segmentation import DiscriminativeLoss


class TestDiscriminativeLoss:
    """Tests for pointtorch.losses.instance_segmentation.DiscriminativeLoss."""

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_minimum_loss(self, reduction: Literal["none", "mean", "sum"], device: str):
        weight_var = 1
        weight_dist = 1
        weight_reg = 1
        loss_fn = DiscriminativeLoss(
            delta_var=0.5,
            delta_dist=1.5,
            epsilon=0,
            reduction=reduction,
            weight_var=weight_var,
            weight_dist=weight_dist,
            weight_reg=weight_reg,
        )
        prediction = torch.tensor(
            [[0, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            device=device,
            dtype=torch.float,
        )
        target = torch.tensor([1, 0, 1, 0, 0, 0], device=device, dtype=torch.long)
        batch_indices = torch.tensor([0, 0, 0, 0, 1, 1], device=device, dtype=torch.long)

        expected_loss_var = torch.tensor([0, 0], dtype=torch.float)
        expected_loss_dist = torch.tensor([0, 0], dtype=torch.float)
        expected_loss_reg = torch.tensor([2, 0], dtype=torch.float)

        expected_loss = (
            expected_loss_var * weight_var + expected_loss_dist * weight_dist + expected_loss_reg * weight_reg
        )

        if reduction == "mean":
            expected_loss = expected_loss.mean()
        elif reduction == "sum":
            expected_loss = expected_loss.sum()

        loss = loss_fn(prediction, target, batch_indices)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_non_zero_loss(self, reduction: Literal["none", "mean", "sum"], device: str):
        weight_var = 1
        weight_dist = 1
        weight_reg = 1
        loss_fn = DiscriminativeLoss(
            delta_var=0.5,
            delta_dist=1.5,
            epsilon=0,
            reduction=reduction,
            weight_var=weight_var,
            weight_dist=weight_dist,
            weight_reg=weight_reg,
        )
        prediction = torch.tensor(
            [
                [0, -1, 0, 0],
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [4, 0, 0, 0],
                [3, 0, 0, 0],
                [5, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            device=device,
            dtype=torch.float,
        )
        target = torch.tensor([1, 0, 1, 0, 2, 2, 0, 0], device=device, dtype=torch.long)
        batch_indices = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], device=device, dtype=torch.long)

        expected_loss_var = torch.tensor([(np.array([0.5, 1.5, 0.5]) ** 2).mean(), 0], dtype=torch.float)
        expected_loss_dist = torch.tensor([(np.array([1, 0, 1, 1, 0, 1]) ** 2).mean(), 0], dtype=torch.float)
        expected_loss_reg = torch.tensor([(0 + 2 + 4) / 3, 0], dtype=torch.float)

        expected_loss = (
            expected_loss_var * weight_var + expected_loss_dist * weight_dist + expected_loss_reg * weight_reg
        )

        if reduction == "mean":
            expected_loss = expected_loss.mean()
        elif reduction == "sum":
            expected_loss = expected_loss.sum()

        loss = loss_fn(prediction, target, batch_indices)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    def test_value_error_on_invalid_reduction(self):
        with pytest.raises(ValueError):
            DiscriminativeLoss(reduction="invalid")

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_with_mask(self, device: str):
        loss_fn = DiscriminativeLoss(reduction="mean", weight_reg=0)
        prediction = torch.tensor(
            [[1, 0, 0, 0], [0, 5, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 5, 0, 0], [10, 0, 0, 0]],
            device=device,
            dtype=torch.float,
        )
        target = torch.tensor([1, 0, 1, -1, 0, -1], device=device)
        batch_indices = torch.tensor([0, 0, 0, 0, 0, 0], device=device, dtype=torch.long)
        mask = torch.tensor([True, True, True, False, True, False], device=device)

        loss = loss_fn(prediction, target, batch_indices, mask=mask)
        expected_loss = torch.tensor(0)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_no_instances(self, device: str):
        loss_fn = DiscriminativeLoss(reduction="mean")
        prediction = torch.tensor([[1, 0, 0, 0], [0, 2, 0, 0]], device=device)
        target = torch.tensor([-1, -1], device=device)
        batch_indices = torch.tensor([0, 1], device=device, dtype=torch.long)
        mask = torch.tensor([False, False], device=device)

        loss = loss_fn(prediction, target, batch_indices, mask=mask)
        expected_loss = torch.tensor(0)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_single_instance(self, device: str):
        loss_fn = DiscriminativeLoss(
            reduction="mean",
            weight_var=1.0,
            weight_dist=1.0,
            weight_reg=1.0,
        )
        prediction = torch.tensor(
            [[1, 0, 0, 0], [1, 0, 0, 0]],
            device=device,
            dtype=torch.float,
        )
        target = torch.tensor([0, 0], device=device, dtype=torch.long)
        batch_indices = torch.tensor([0, 0], device=device, dtype=torch.long)

        loss = loss_fn(prediction, target, batch_indices)
        expected_loss = torch.tensor(1.0, device=device, dtype=torch.float)

        assert torch.isfinite(loss)
        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_empty_input(self, device: str):
        loss_fn = DiscriminativeLoss(reduction="mean")
        prediction = torch.tensor([], device=device)
        target = torch.tensor([], device=device)
        batch_indices = torch.tensor([], device=device, dtype=torch.long)

        loss = loss_fn(prediction, target, batch_indices)
        expected_loss = torch.tensor(0)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())
