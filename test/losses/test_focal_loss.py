""" Tests for the pointtorch.losses.FocalLoss class. """

import unittest

import hypothesis
from hypothesis.extra.numpy import arrays
from parameterized import parameterized
import numpy
import torch

from pointtorch.losses import CrossEntropyLoss, FocalLoss


class TestFocalLoss(unittest.TestCase):
    """Tests for the pointtorch.losses.FocalLoss class."""

    def setUp(self):
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    def test_invalid_reduction(self):
        with self.assertRaises(ValueError):
            CrossEntropyLoss(reduction="invalid")

    @parameterized.expand(
        [
            ("mean", 0, numpy.array(0.0)),
            ("sum", 0, numpy.array(0.0)),
            ("mean", 2, numpy.array(0.0)),
            ("sum", 2, numpy.array(0.0)),
        ]
    )
    @hypothesis.settings(deadline=None)
    @hypothesis.given(
        apply_softmax=hypothesis.strategies.booleans(),
        device=hypothesis.strategies.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")] if torch.cuda.is_available() else [torch.device("cpu")]
        ),
    )
    def test_correct_prediction(
        self, reduction: str, gamma: float, expected_loss: numpy.ndarray, apply_softmax: bool, device: torch.device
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

    @parameterized.expand(
        [
            ("mean", 1000, 1, numpy.array(1000)),
            ("sum", 1000, 1, numpy.array(1000 * 3)),
            ("mean", 1000, 2, numpy.array(1000)),
            ("sum", 1000, 2, numpy.array(1000 * 3)),
        ]
    )
    @hypothesis.settings(deadline=None)
    @hypothesis.given(
        apply_softmax=hypothesis.strategies.booleans(),
        device=hypothesis.strategies.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")] if torch.cuda.is_available() else [torch.device("cpu")]
        ),
    )
    def test_incorrect_prediction(
        self,
        reduction: str,
        clip_value: float,
        gamma: float,
        expected_loss: numpy.ndarray,
        apply_softmax: bool,
        device: torch.device,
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

    @parameterized.expand(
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
        ]
    )
    def test_probabilistic_predictions(self, reduction: str, gamma: float, expected_loss: numpy.ndarray):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )

        target = torch.tensor([1, 0, 2], device=self.device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=False, reduction=reduction, gamma=gamma)
        focal_loss_module.to(self.device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        cross_entropy_loss_module.to(self.device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @parameterized.expand(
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
        ]
    )
    def test_raw_logits(self, reduction: str, gamma: float, expected_loss: numpy.ndarray):
        prediction = torch.tensor(
            [
                [1, 1, 1],
                [1000, 0, 0],
                [0, 0, 1000],
            ],
            device=self.device,
            dtype=torch.float,
        )
        target = torch.tensor([2, 0, 1], device=self.device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=True, reduction=reduction, gamma=gamma)
        focal_loss_module.to(self.device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=True, reduction=reduction)
        cross_entropy_loss_module.to(self.device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @parameterized.expand([("mean",), ("sum",), ("none",)])
    @hypothesis.given(prediction=arrays(float, (3, 3), elements=hypothesis.strategies.floats(0, 100)))
    def test_gamma_zero(self, reduction: str, prediction: numpy.ndarray):
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        cross_entropy_loss_module = torch.nn.CrossEntropyLoss(reduction=reduction)
        cross_entropy_loss_module.to(self.device)
        loss_module = FocalLoss(apply_softmax=True, reduction=reduction, gamma=0)
        loss_module.to(self.device)

        prediction = torch.from_numpy(prediction).to(self.device)
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()
        focal_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(cross_entropy_loss, focal_loss, atol=1e-07)

    @parameterized.expand(
        [
            (
                "mean",
                0,
                numpy.array([0.8, 1.2, 1.0]),
                numpy.array([0.8 * -numpy.log(0.25), 1.2 * -numpy.log(0.8), 1.0 * -numpy.log(0.1)]).mean(),
            ),
        ]
    )
    def test_point_weighting(
        self, reduction: str, gamma: float, point_weight: numpy.ndarray, expected_loss: numpy.ndarray
    ):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        focal_loss_module = FocalLoss(apply_softmax=False, reduction=reduction, gamma=gamma)
        focal_loss_module.to(self.device)
        cross_entropy_loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        cross_entropy_loss_module.to(self.device)

        focal_loss = (
            focal_loss_module(prediction, target, point_weight=torch.from_numpy(point_weight).to(self.device))
            .detach()
            .cpu()
            .numpy()
        )
        cross_entropy_loss = (
            cross_entropy_loss_module(prediction, target, point_weight=torch.from_numpy(point_weight).to(self.device))
            .detach()
            .cpu()
            .numpy()
        )

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @parameterized.expand(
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
        ]
    )
    def test_class_weighting(self, reduction: str, gamma: float, weight: numpy.ndarray, expected_loss: numpy.ndarray):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        focal_loss_module = FocalLoss(
            apply_softmax=False, reduction=reduction, gamma=gamma, weight=torch.from_numpy(weight)
        )
        focal_loss_module.to(self.device)
        cross_entropy_loss_module = CrossEntropyLoss(
            apply_softmax=False, reduction=reduction, weight=torch.from_numpy(weight)
        )
        cross_entropy_loss_module.to(self.device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)

    @parameterized.expand(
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
        ]
    )
    def test_label_smoothing(self, reduction: str, label_smoothing: float, gamma: float, expected_loss: numpy.ndarray):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        focal_loss_module = FocalLoss(
            apply_softmax=False, label_smoothing=label_smoothing, reduction=reduction, gamma=gamma
        )
        focal_loss_module.to(self.device)

        cross_entropy_loss_module = CrossEntropyLoss(
            apply_softmax=False,
            label_smoothing=label_smoothing,
            reduction=reduction,
        )
        cross_entropy_loss_module.to(self.device)

        focal_loss = focal_loss_module(prediction, target).detach().cpu().numpy()
        cross_entropy_loss = cross_entropy_loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, focal_loss, atol=1e-07)

        if gamma == 0:
            numpy.testing.assert_array_equal(focal_loss, cross_entropy_loss)
