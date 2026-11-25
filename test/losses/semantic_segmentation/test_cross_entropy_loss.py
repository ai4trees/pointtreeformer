"""Tests for the pointtorch.losses.CrossEntropyLoss class."""

from typing import Literal, Optional

import numpy
import pytest
import torch

from pointtorch_dev.losses.semantic_segmentation import CrossEntropyLoss


class TestCrossEntropyLoss:
    """Tests for the pointtorch.losses.CrossEntropyLoss class."""

    def test_invalid_reduction(self):
        with pytest.raises(ValueError):
            CrossEntropyLoss(reduction="invalid")

    @pytest.mark.parametrize(
        "reduction, expected_loss",
        [
            ("mean", numpy.array(0.0)),
            ("sum", numpy.array(0.0)),
            ("none", numpy.array([0.0, 0.0, 0.0])),
        ],
    )
    @pytest.mark.parametrize("apply_softmax", [True, False])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_correct_prediction(
        self,
        reduction: Literal["none", "mean", "sum"],
        expected_loss: numpy.ndarray,
        apply_softmax: bool,
        device: str,
    ):
        if apply_softmax:
            prediction = torch.tensor([[0, 0, 1000], [1000, 0, 0], [0, 1000, 0]], device=device, dtype=torch.float)
        else:
            prediction = torch.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]], device=device, dtype=torch.float)

        target = torch.tensor([2, 0, 1], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=apply_softmax, reduction=reduction)
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_equal(expected_loss, actual_loss)

    @pytest.mark.parametrize(
        "reduction, clip_value, expected_loss",
        [
            ("mean", 1000, numpy.array(1000)),
            ("sum", 1000, numpy.array(1000 * 3)),
            ("none", 1000, numpy.array([1000] * 3)),
        ],
    )
    @pytest.mark.parametrize("apply_softmax", [True, False])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_incorrect_prediction(
        self,
        reduction: Literal["none", "mean", "sum"],
        clip_value: float,
        expected_loss: numpy.ndarray,
        apply_softmax: bool,
        device: str,
    ):
        if apply_softmax:
            prediction = torch.tensor([[1000, 0, 0], [0, 0, 1000], [0, 1000, 0]], device=device, dtype=torch.float)
        else:
            prediction = torch.as_tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], device=device, dtype=torch.float)
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=apply_softmax, clip_value=clip_value, reduction=reduction)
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
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @pytest.mark.parametrize(
        "reduction, expected_loss",
        [
            (
                "none",
                numpy.array(
                    [
                        -numpy.log(1 / 3),
                        -numpy.log(1),
                        # this is because PyTorch's cross-entropy loss combines the log and softmax operations
                        # therefore this value corresponds to the value of the raw logit
                        1000,
                    ]
                ),
            )
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_raw_logits(self, reduction: Literal["none", "mean", "sum"], expected_loss: numpy.ndarray, device: str):
        prediction = torch.tensor(
            [
                [1, 1, 1],
                [1000, 0, 0],
                [0, 0, 1000],
            ],
            device=device,
            dtype=torch.float,
        )
        target = torch.tensor([2, 0, 1], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=True, reduction=reduction)
        loss_module.to(device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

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
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        loss_module.to(device)
        actual_loss = (
            loss_module(prediction, target, point_weight=torch.from_numpy(point_weight).to(device))
            .detach()
            .cpu()
            .numpy()
        )

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @pytest.mark.parametrize(
        "reduction, class_weight, expected_loss",
        [
            (
                "mean",
                numpy.array([0.1, 0.2, 0.7]),
                numpy.array([-0.2 * numpy.log(0.25), -0.1 * numpy.log(0.8), -0.7 * numpy.log(0.1)]).mean(),
            ),
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_class_weighting(
        self,
        reduction: Literal["none", "mean", "sum"],
        class_weight: numpy.ndarray,
        expected_loss: numpy.ndarray,
        device: str,
    ):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.tensor([1, 0, 2], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(
            apply_softmax=False, reduction=reduction, weight=torch.from_numpy(class_weight).float()
        )
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @pytest.mark.parametrize("apply_softmax", (True, False))
    @pytest.mark.parametrize("point_weight", (None, numpy.array([0.1, 0.8, 0.7])))
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_ignore_index(self, apply_softmax: bool, point_weight: numpy.ndarray, device: str):

        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )

        if apply_softmax:
            # compute logits for target probabilities
            prediction = torch.log(prediction)
            prediction = prediction - 1 / len(prediction) * prediction.sum()

        target = torch.tensor([1, 0, -1], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=apply_softmax, ignore_index=-1, reduction="mean")
        loss_module.to(device)

        expected_loss = numpy.array([-numpy.log(0.25), -numpy.log(0.8)])

        if point_weight is not None:
            expected_loss = expected_loss * point_weight[:2]
            point_weight = torch.from_numpy(point_weight).to(device)

        expected_loss = expected_loss.mean()

        actual_loss = loss_module(prediction, target, point_weight=point_weight).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @pytest.mark.parametrize("reduction", ("none", "mean", "sum"))
    @pytest.mark.parametrize("weight", (None, torch.tensor([1.0, 2.0, 3.0])))
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_all_ignored_targets(
        self, reduction: Literal["none", "mean", "sum"], weight: Optional[torch.Tensor], device: str
    ):
        prediction = torch.randn((3, 3), device=device, requires_grad=True)
        target = torch.tensor([-1, -1, -1], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(ignore_index=-1, reduction=reduction, weight=weight)
        loss_module.to(device)

        actual_loss = loss_module(prediction, target)

        if reduction == "none":
            assert actual_loss.numel() == 0
        else:
            numpy.testing.assert_equal(numpy.array(0.0), actual_loss.detach().cpu().numpy())
            actual_loss.backward()
            numpy.testing.assert_equal(numpy.zeros((3, 3)), prediction.grad.cpu().numpy())

    # the formula for cross-entropy loss with label smoothing is -log(prediction) * smooth_target
    # where smooth_target = 1 / label_smoothing + (1 - label_smoothing)
    @pytest.mark.parametrize(
        "reduction, label_smoothing, expected_loss",
        [
            (
                "none",
                0.1,
                numpy.array(
                    [
                        [
                            -numpy.log(0.5) * (0.1 / 3),
                            -numpy.log(0.25) * (0.1 / 3 + 1 - 0.1),
                            -numpy.log(0.25) * (0.1 / 3),
                        ],
                        [
                            -numpy.log(0.8) * (0.1 / 3 + 1 - 0.1),
                            -numpy.log(0.1) * (0.1 / 3),
                            -numpy.log(0.1) * (0.1 / 3),
                        ],
                        [
                            -numpy.log(0.6) * (0.1 / 3),
                            -numpy.log(0.3) * (0.1 / 3),
                            -numpy.log(0.1) * (0.1 / 3 + 1 - 0.1),
                        ],
                    ]
                ).sum(axis=1),
            )
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_label_smoothing(
        self,
        reduction: Literal["none", "mean", "sum"],
        label_smoothing: float,
        expected_loss: numpy.ndarray,
        device: str,
    ):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.tensor([1, 0, 2], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction, label_smoothing=label_smoothing)
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)
