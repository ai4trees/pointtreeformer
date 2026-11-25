"""Tests for the pointtorch.losses.FocalLoss class."""

from typing import Literal, Optional

import hypothesis
from hypothesis.extra.numpy import arrays
import numpy
import pytest
import torch

from pointtorch_dev.losses.semantic_segmentation import CrossEntropyLoss, FocalLoss


class TestFocalLoss:
    """Tests for the pointtorch.losses.FocalLoss class."""

    def test_invalid_reduction(self):
        with pytest.raises(ValueError):
            CrossEntropyLoss(reduction="invalid")

    @pytest.mark.parametrize(
        "reduction, gamma, expected_loss",
        [
            ("mean", 0, numpy.array(0.0)),
            ("sum", 0, numpy.array(0.0)),
            ("mean", 2, numpy.array(0.0)),
            ("sum", 2, numpy.array(0.0)),
        ],
    )
    @pytest.mark.parametrize("apply_softmax", [True, False])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_correct_prediction(
        self,
        reduction: Literal["none", "mean", "sum"],
        gamma: float,
        expected_loss: numpy.ndarray,
        apply_softmax: bool,
        device: str,
    ):
        if apply_softmax:
            prediction = torch.tensor([[0, 0, 1000], [1000, 0, 0], [0, 1000, 0]], device=device, dtype=torch.float)
        else:
            prediction = torch.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]], device=device, dtype=torch.float)

        target = torch.as_tensor([2, 0, 1], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=apply_softmax, reduction=reduction, gamma=gamma)
        focal_loss_module.to(device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=apply_softmax, reduction=reduction)
        cross_entropy_loss_module.to(device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss)

        if gamma == 0:
            numpy.testing.assert_equal(focal_loss, cross_entropy_loss)

    @pytest.mark.parametrize(
        "reduction, clip_value, gamma, expected_loss",
        [
            ("mean", 1000, 1, numpy.array(1000)),
            ("sum", 1000, 1, numpy.array(1000 * 3)),
            ("mean", 1000, 2, numpy.array(1000)),
            ("sum", 1000, 2, numpy.array(1000 * 3)),
        ],
    )
    @pytest.mark.parametrize("apply_softmax", [True, False])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_incorrect_prediction(
        self,
        reduction: Literal["none", "mean", "sum"],
        clip_value: float,
        gamma: float,
        expected_loss: numpy.ndarray,
        apply_softmax: bool,
        device: str,
    ):
        if apply_softmax:
            prediction = torch.tensor([[1000, 0, 0], [0, 0, 1000], [0, 1000, 0]], device=device, dtype=torch.float)
        else:
            prediction = torch.tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], device=device, dtype=torch.float)
        target = torch.tensor([1, 0, 2], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=False, clip_value=clip_value, reduction=reduction, gamma=gamma)
        focal_loss_module.to(device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=False, clip_value=clip_value, reduction=reduction)
        cross_entropy_loss_module.to(device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @pytest.mark.parametrize(
        "reduction, gamma, expected_loss",
        [
            (
                "mean",
                1,
                numpy.array(
                    [-(1 - 0.25) * numpy.log(0.25), -(1 - 0.8) * numpy.log(0.8), -(1 - 0.1) * numpy.log(0.1)]
                ).mean(),
            ),
            (
                "mean",
                2,
                numpy.array(
                    [
                        -((1 - 0.25) ** 2) * numpy.log(0.25),
                        -((1 - 0.8) ** 2) * numpy.log(0.8),
                        -((1 - 0.1) ** 2) * numpy.log(0.1),
                    ]
                ).mean(),
            ),
            (
                "sum",
                1,
                numpy.array(
                    [-(1 - 0.25) * numpy.log(0.25), -(1 - 0.8) * numpy.log(0.8), -(1 - 0.1) * numpy.log(0.1)]
                ).sum(),
            ),
            (
                "sum",
                2,
                numpy.array(
                    [
                        -((1 - 0.25) ** 2) * numpy.log(0.25),
                        -((1 - 0.8) ** 2) * numpy.log(0.8),
                        -((1 - 0.1) ** 2) * numpy.log(0.1),
                    ]
                ).sum(),
            ),
            (
                "none",
                1,
                numpy.array([-(1 - 0.25) * numpy.log(0.25), -(1 - 0.8) * numpy.log(0.8), -(1 - 0.1) * numpy.log(0.1)]),
            ),
            (
                "none",
                2,
                numpy.array(
                    [
                        -((1 - 0.25) ** 2) * numpy.log(0.25),
                        -((1 - 0.8) ** 2) * numpy.log(0.8),
                        -((1 - 0.1) ** 2) * numpy.log(0.1),
                    ]
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_probabilistic_predictions(
        self, reduction: Literal["none", "mean", "sum"], gamma: float, expected_loss: numpy.ndarray, device: str
    ):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )

        target = torch.tensor([1, 0, 2], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=False, reduction=reduction, gamma=gamma)
        focal_loss_module.to(device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        cross_entropy_loss_module.to(device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @pytest.mark.parametrize(
        "reduction, gamma, expected_loss",
        [
            (
                "none",
                2,
                numpy.array(
                    [
                        -((2 / 3) ** 2) * numpy.log(1 / 3),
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
    def test_raw_logits(
        self, reduction: Literal["none", "mean", "sum"], gamma: float, expected_loss: numpy.ndarray, device: str
    ):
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

        focal_loss_module = FocalLoss(apply_softmax=True, reduction=reduction, gamma=gamma)
        focal_loss_module.to(device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=True, reduction=reduction)
        cross_entropy_loss_module.to(device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
    @hypothesis.given(prediction=arrays(float, (3, 3), elements=hypothesis.strategies.floats(0, 100)))
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_gamma_zero(self, reduction: Literal["none", "mean", "sum"], prediction: numpy.ndarray, device: str):
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        cross_entropy_loss_module = torch.nn.CrossEntropyLoss(reduction=reduction)
        cross_entropy_loss_module.to(device)
        loss_module = FocalLoss(apply_softmax=True, reduction=reduction, gamma=0)
        loss_module.to(device)

        prediction_torch = torch.from_numpy(prediction).to(device)
        cross_entropy_loss = cross_entropy_loss_module(prediction_torch, target).detach().cpu().numpy()
        focal_loss = loss_module(prediction_torch, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(cross_entropy_loss, focal_loss, atol=1e-07)

    @pytest.mark.parametrize(
        "reduction, gamma, point_weight, expected_loss",
        [
            (
                "mean",
                0,
                numpy.array([0.8, 1.2, 1.0]),
                numpy.array([0.8 * -numpy.log(0.25), 1.2 * -numpy.log(0.8), 1.0 * -numpy.log(0.1)]).mean(),
            ),
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_point_weighting(
        self,
        reduction: Literal["none", "mean", "sum"],
        gamma: float,
        point_weight: numpy.ndarray,
        expected_loss: numpy.ndarray,
        device: str,
    ):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=False, reduction=reduction, gamma=gamma)
        focal_loss_module.to(device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        cross_entropy_loss_module.to(device)

        focal_loss = (
            focal_loss_module(prediction, target, point_weight=torch.from_numpy(point_weight).to(device))
            .detach()
            .cpu()
            .numpy()
        )
        cross_entropy_loss = (
            cross_entropy_loss_module(prediction, target, point_weight=torch.from_numpy(point_weight).to(device))
            .detach()
            .cpu()
            .numpy()
        )

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @pytest.mark.parametrize(
        "reduction, gamma, weight, expected_loss",
        [
            (
                "mean",
                0,
                numpy.array([0.1, 0.2, 0.7], dtype=numpy.float32),
                numpy.array([-0.2 * numpy.log(0.25), -0.1 * numpy.log(0.8), -0.7 * numpy.log(0.1)]).mean(),
            ),
            (
                "sum",
                0,
                numpy.array([0.1, 0.2, 0.7], dtype=numpy.float32),
                numpy.array([-0.2 * numpy.log(0.25), -0.1 * numpy.log(0.8), -0.7 * numpy.log(0.1)]).sum(),
            ),
            (
                "none",
                0,
                numpy.array([0.1, 0.2, 0.7], dtype=numpy.float32),
                numpy.array([-0.2 * numpy.log(0.25), -0.1 * numpy.log(0.8), -0.7 * numpy.log(0.1)]),
            ),
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_class_weighting(
        self,
        reduction: Literal["none", "mean", "sum"],
        gamma: float,
        weight: numpy.ndarray,
        expected_loss: numpy.ndarray,
        device: str,
    ):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(
            apply_softmax=False, reduction=reduction, gamma=gamma, weight=torch.from_numpy(weight)
        )
        focal_loss_module.to(device)
        cross_entropy_loss_module = CrossEntropyLoss(
            apply_softmax=False, reduction=reduction, weight=torch.from_numpy(weight)
        )
        cross_entropy_loss_module.to(device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_ignore_index(self, device: str):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, -1], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=False, gamma=0, ignore_index=-1, reduction="mean")
        focal_loss_module.to(device)
        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()

        expected_loss = numpy.array([-numpy.log(0.25), -numpy.log(0.8)]).mean()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

    @pytest.mark.parametrize("reduction", ("none", "mean", "sum"))
    @pytest.mark.parametrize("weight", (None, torch.tensor([1.0, 2.0, 3.0])))
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_all_ignored_targets(
        self, reduction: Literal["none", "mean", "sum"], weight: Optional[torch.Tensor], device: str
    ):
        prediction = torch.randn((3, 3), device=device, requires_grad=True)
        target = torch.tensor([-1, -1, -1], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(ignore_index=-1, reduction=reduction, weight=weight)
        focal_loss_module.to(device)

        focal_loss = focal_loss_module(prediction, target)

        if reduction == "none":
            assert focal_loss.numel() == 0
        else:
            numpy.testing.assert_equal(numpy.array(0.0), focal_loss.detach().cpu().numpy())
            focal_loss.backward()
            numpy.testing.assert_equal(numpy.zeros((3, 3)), prediction.grad.cpu().numpy())

    @pytest.mark.parametrize(
        "reduction, label_smoothing, gamma, expected_loss",
        [
            (
                "none",
                0.1,
                1,
                numpy.array(
                    [
                        (1 - 0.25)
                        * (
                            -numpy.log(0.25) * (0.1 / 3 + 1 - 0.1)
                            - numpy.log(0.5) * (0.1 / 3)
                            - numpy.log(0.25) * (0.1 / 3)
                        ),
                        (1 - 0.8)
                        * (
                            -numpy.log(0.8) * (0.1 / 3 + 1 - 0.1)
                            - numpy.log(0.1) * (0.1 / 3)
                            - numpy.log(0.1) * (0.1 / 3)
                        ),
                        (1 - 0.1)
                        * (
                            -numpy.log(0.1) * (0.1 / 3 + 1 - 0.1)
                            - numpy.log(0.3) * (0.1 / 3)
                            - numpy.log(0.6) * (0.1 / 3)
                        ),
                    ]
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_label_smoothing(
        self,
        reduction: Literal["none", "mean", "sum"],
        label_smoothing: float,
        gamma: float,
        expected_loss: numpy.ndarray,
        device: str,
    ):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        focal_loss_module = FocalLoss(
            apply_softmax=False, label_smoothing=label_smoothing, reduction=reduction, gamma=gamma
        )
        focal_loss_module.to(device)

        cross_entropy_loss_module = CrossEntropyLoss(
            apply_softmax=False,
            label_smoothing=label_smoothing,
            reduction=reduction,
        )
        cross_entropy_loss_module.to(device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)
