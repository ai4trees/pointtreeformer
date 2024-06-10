""" Tests for pointtorch.losses.instance_segmentation.OffsetL2Loss. """

from typing import Literal

import numpy
import pytest
import torch

from pointtorch.losses.instance_segmentation import OffsetL2Loss


class TestOffsetL2Loss:
    """Tests for pointtorch.losses.instance_segmentation.OffsetL2Loss."""

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_zero_loss(self, reduction: Literal["none", "mean", "sum"], device: str):
        loss_fn = OffsetL2Loss(reduction=reduction)
        prediction = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], device=device)
        target = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], device=device)

        loss = loss_fn(prediction, target)
        if reduction == "none":
            expected_loss = torch.tensor([0.0, 0.0])
        else:
            expected_loss = torch.tensor([0.0])
        numpy.testing.assert_array_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_non_zero_loss(self, reduction: Literal["none", "mean", "sum"], device: str):
        loss_fn = OffsetL2Loss(reduction=reduction)
        prediction = torch.tensor([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]], device=device)
        target = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], device=device)

        loss = loss_fn(prediction, target)
        if reduction == "none":
            expected_loss = torch.tensor([torch.sqrt(torch.tensor(3.0)), torch.sqrt(torch.tensor(12.0))])
        elif reduction == "mean":
            expected_loss = (torch.sqrt(torch.tensor(3.0)) + torch.sqrt(torch.tensor(12.0))) / 2
        else:
            expected_loss = torch.sqrt(torch.tensor(3.0)) + torch.sqrt(torch.tensor(12.0))
        numpy.testing.assert_array_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())

    def test_value_error_on_invalid_reduction(self):
        with pytest.raises(ValueError):
            OffsetL2Loss(reduction="invalid")

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_with_mask(self, device: str):
        loss_fn = OffsetL2Loss(reduction="mean")
        prediction = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], device=device)
        target = torch.tensor([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0], [1.0, 1.0, 1.0]], device=device)
        mask = torch.tensor([True, False, True], device=device)

        loss = loss_fn(prediction, target, mask=mask)
        expected_loss = torch.sqrt(torch.tensor(3.0))
        numpy.testing.assert_array_equal(expected_loss.cpu().numpy(), loss.cpu().numpy())
