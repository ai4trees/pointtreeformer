"""Tests for pointtorch_dev.losses.semantic_segmentation.BinaryDiceLoss."""

import pytest

import torch

from pointtorch_dev.losses.semantic_segmentation import BinaryDiceLoss


class TestBinaryDiceLoss:
    """Tests for pointtorch_dev.losses.semantic_segmentation.BinaryDiceLoss."""

    @pytest.mark.parametrize("apply_sigmoid", (True, False))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_correct_prediction(self, apply_sigmoid: bool, device: str):
        loss_module = BinaryDiceLoss(apply_sigmoid=apply_sigmoid, epsilon=0)

        if apply_sigmoid:
            prediction = torch.tensor([1000, 1000, -1000, 1000, -1000, -1000], device=device, dtype=torch.float)
        else:
            prediction = torch.tensor([1, 1, 0, 1, 0, 0], device=device, dtype=torch.float)

        target = torch.tensor([1, 1, 0, 1, 0, 0], device=device, dtype=torch.long)

        expected_loss = 0

        loss = loss_module(prediction, target).item()

        assert expected_loss == loss

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_incorrect_prediction(self, device: str):
        eps = 1e-8

        loss_module = BinaryDiceLoss(apply_sigmoid=False, epsilon=eps)

        prediction = torch.tensor([0.5, 0.9, 0.1, 1, 0, 0.2], device=device, dtype=torch.float)

        target = torch.tensor([1, 1, 0, 1, 0, 0], device=device, dtype=torch.long)

        expected_loss = 1 - 2 * (0.5 + 0.9 + 1 + eps) / (0.5 + 0.9 + 0.1 + 1 + 0.2 + 3 + eps)

        loss = loss_module(prediction, target).item()

        assert pytest.approx(expected_loss) == loss

    @pytest.mark.parametrize("ignore_index", (-1, -2))
    @pytest.mark.parametrize("apply_sigmoid", (True, False))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_ignore_index(self, ignore_index: int, apply_sigmoid: bool, device: str):
        loss_module = BinaryDiceLoss(apply_sigmoid=apply_sigmoid, ignore_index=ignore_index, epsilon=0)

        if apply_sigmoid:
            prediction = torch.tensor([[1000, 1000, -1000], [1000, -1000, 1000]], device=device, dtype=torch.float)
        else:
            prediction = torch.tensor([[1, 1, 0], [1, 0, 1]], device=device, dtype=torch.float)

        target = torch.tensor([[1, 1, 0], [1, ignore_index, ignore_index]], device=device, dtype=torch.long)

        expected_loss = 0

        loss = loss_module(prediction, target).item()

        assert expected_loss == loss
