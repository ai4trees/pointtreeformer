"""Tests for pointtorch_dev.losses.semantic_segmentation.BinaryCrossEntropyLoss."""

from typing import Literal

import numpy
import pytest
import torch

from pointtorch_dev.losses.semantic_segmentation import BinaryCrossEntropyLoss


class TestBinaryCrossEntropyLoss:
    """Tests for pointtorch_dev.losses.semantic_segmentation.BinaryCrossEntropyLoss."""

    def test_invalid_reduction(self):
        with pytest.raises(ValueError):
            BinaryCrossEntropyLoss(reduction="invalid")

    @pytest.mark.parametrize(
        "reduction, expected_loss",
        [
            ("mean", numpy.array(0.0)),
            ("sum", numpy.array(0.0)),
            ("none", numpy.array([0.0, 0.0, 0.0])),
        ],
    )
    @pytest.mark.parametrize("apply_sigmoid", [True, False])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_correct_prediction(
        self,
        reduction: Literal["none", "mean", "sum"],
        expected_loss: numpy.ndarray,
        apply_sigmoid: bool,
        device: str,
    ):
        if apply_sigmoid:
            prediction = torch.tensor([1000, -1000, 1000], device=device, dtype=torch.float)
        else:
            prediction = torch.tensor([1, 0, 1], device=device, dtype=torch.float)

        target = torch.tensor([1, 0, 1], device=device, dtype=torch.long)

        loss_module = BinaryCrossEntropyLoss(apply_sigmoid=apply_sigmoid, reduction=reduction)
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_equal(actual_loss, expected_loss)

    @pytest.mark.parametrize(
        "reduction, expected_loss",
        [
            ("mean", numpy.array(100)),
            ("sum", numpy.array(100 * 3)),
            ("none", numpy.array([100] * 3)),
        ],
    )
    @pytest.mark.parametrize("apply_sigmoid", [True, False])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_incorrect_prediction(
        self,
        reduction: Literal["none", "mean", "sum"],
        expected_loss: numpy.ndarray,
        apply_sigmoid: bool,
        device: str,
    ):
        if apply_sigmoid:
            prediction = torch.tensor([-100, 100, -100], device=device, dtype=torch.float)
        else:
            prediction = torch.as_tensor([0, 1, 0], device=device, dtype=torch.float)
        target = torch.as_tensor([1, 0, 1], device=device, dtype=torch.long)

        loss_module = BinaryCrossEntropyLoss(apply_sigmoid=apply_sigmoid, reduction=reduction)
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss)

    @pytest.mark.parametrize(
        "reduction, expected_loss",
        [
            ("mean", numpy.array([-numpy.log(0.25), -numpy.log(0.8), -numpy.log(0.1)]).mean()),
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_probabilistic_predictions(
        self, reduction: Literal["none", "mean", "sum"], expected_loss: numpy.ndarray, device: str
    ):
        prediction = torch.as_tensor([0.25, 0.2, 0.1], device=device, dtype=torch.float)
        target = torch.as_tensor([1, 0, 1], device=device, dtype=torch.long)

        loss_module = BinaryCrossEntropyLoss(apply_sigmoid=False, reduction=reduction)
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(actual_loss, expected_loss, atol=1e-07)

    @pytest.mark.parametrize(
        "reduction, point_weight, expected_loss",
        [
            (
                "mean",
                numpy.array([0.8, 1.2, 1.0]),
                numpy.array([0.8 * -numpy.log(0.25), 1.2 * -numpy.log(0.8), 1.0 * -numpy.log(0.1)]).mean(),
            ),
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_point_weighting(
        self,
        reduction: Literal["none", "mean", "sum"],
        point_weight: numpy.ndarray,
        expected_loss: numpy.ndarray,
        device: str,
    ):
        prediction = torch.as_tensor([0.25, 0.2, 0.1], device=device, dtype=torch.float)
        target = torch.as_tensor([1, 0, 1], device=device, dtype=torch.long)

        loss_module = BinaryCrossEntropyLoss(apply_sigmoid=False, reduction=reduction)
        loss_module.to(device)
        actual_loss = (
            loss_module(prediction, target, point_weight=torch.from_numpy(point_weight).to(device))
            .detach()
            .cpu()
            .numpy()
        )

        numpy.testing.assert_allclose(actual_loss, expected_loss, atol=1e-07)

    @pytest.mark.parametrize("apply_sigmoid", (True, False))
    @pytest.mark.parametrize("point_weight", (None, numpy.array([0.1, 0.8, 0.7])))
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_ignore_index(self, apply_sigmoid: bool, point_weight: numpy.ndarray, device: str):

        prediction = torch.tensor([0.25, 0.8, 0.5], device=device, dtype=torch.float)

        if apply_sigmoid:
            # compute logits for target probabilities
            prediction = torch.logit(prediction)

        target = torch.tensor([1, 0, -1], device=device, dtype=torch.long)

        loss_module = BinaryCrossEntropyLoss(apply_sigmoid=apply_sigmoid, ignore_index=-1, reduction="mean")
        loss_module.to(device)

        expected_loss = numpy.array([-numpy.log(0.25), -numpy.log(0.2)])

        if point_weight is not None:
            expected_loss = expected_loss * point_weight[:2]
            point_weight = torch.from_numpy(point_weight).to(device)

        expected_loss = expected_loss.mean()

        actual_loss = loss_module(prediction, target, point_weight=point_weight).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @pytest.mark.parametrize("apply_sigmoid", (True, False))
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_ignore_index_all_points_masked(self, apply_sigmoid: bool, device: str):

        prediction = torch.tensor([0.25, 0.8, 0.5], device=device, dtype=torch.float)

        if apply_sigmoid:
            # compute logits for target probabilities
            prediction = torch.logit(prediction)

        target = torch.tensor([-1, -1, -1], device=device, dtype=torch.long)

        loss_module = BinaryCrossEntropyLoss(apply_sigmoid=apply_sigmoid, ignore_index=-1, reduction="mean")
        loss_module.to(device)

        expected_loss = numpy.array([0])

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(actual_loss, expected_loss, atol=1e-07)

    @pytest.mark.parametrize("reduction", ("none", "mean", "sum"))
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_all_ignored_targets(self, reduction: Literal["none", "mean", "sum"], device: str):
        prediction = torch.tensor([0.8, 0.2, 0.7], device=device, dtype=torch.float)
        target = torch.tensor([-1, -1, -1], device=device, dtype=torch.long)

        loss_module = BinaryCrossEntropyLoss(apply_sigmoid=False, ignore_index=-1, reduction=reduction)
        loss_module.to(device)

        actual_loss = loss_module(prediction, target)

        if reduction == "none":
            assert actual_loss.numel() == 0
        else:
            numpy.testing.assert_equal(numpy.array(0.0), actual_loss.detach().cpu().numpy())
