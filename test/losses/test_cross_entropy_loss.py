""" Tests for the pointtorch.losses.CrossEntropyLoss class. """

import unittest

import hypothesis
from parameterized import parameterized
import numpy
import torch

from pointtorch.losses import CrossEntropyLoss


class TestCrossEntropyLoss(unittest.TestCase):
    """Tests for the pointtorch.losses.CrossEntropyLoss class."""

    def setUp(self):
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    def test_invalid_reduction(self):
        with self.assertRaises(ValueError):
            CrossEntropyLoss(reduction="invalid")

    @parameterized.expand(
        [
            ("mean", numpy.array(0.0)),
            ("sum", numpy.array(0.0)),
            ("none", numpy.array([0.0, 0.0, 0.0])),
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
        self, reduction: str, expected_loss: numpy.ndarray, apply_softmax: bool, device: torch.device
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

    @parameterized.expand(
        [
            ("mean", 1000, numpy.array(1000)),
            ("sum", 1000, numpy.array(1000 * 3)),
            ("none", 1000, numpy.array([1000] * 3)),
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
        self, reduction: str, clip_value: float, expected_loss: numpy.ndarray, apply_softmax: bool, device: torch.device
    ):
        if apply_softmax:
            prediction = torch.tensor([[1000, 0, 0], [0, 0, 1000], [0, 1000, 0]], device=device, dtype=torch.float)
        else:
            prediction = torch.as_tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], device=device, dtype=torch.float)
        target = torch.as_tensor([1, 0, 2], device=device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=False, clip_value=clip_value, reduction=reduction)
        loss_module.to(device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss)

    @parameterized.expand(
        [
            ("mean", numpy.array([-numpy.log(0.25), -numpy.log(0.8), -numpy.log(0.1)]).mean()),
        ]
    )
    def test_probabilistic_predictions(self, reduction: str, expected_loss: numpy.ndarray):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        loss_module.to(self.device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @parameterized.expand(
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
        ]
    )
    def test_raw_logits(self, reduction: str, expected_loss: numpy.ndarray):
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

        loss_module = CrossEntropyLoss(apply_softmax=True, reduction=reduction)
        loss_module.to(self.device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @parameterized.expand(
        [
            (
                "mean",
                numpy.array([0.8, 1.2, 1.0]),
                numpy.array([0.8 * -numpy.log(0.25), 1.2 * -numpy.log(0.8), 1.0 * -numpy.log(0.1)]).mean(),
            ),
        ]
    )
    def test_point_weighting(self, reduction: str, point_weight: numpy.ndarray, expected_loss: numpy.ndarray):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction)
        loss_module.to(self.device)
        actual_loss = (
            loss_module(prediction, target, point_weight=torch.from_numpy(point_weight).to(self.device))
            .detach()
            .cpu()
            .numpy()
        )

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @parameterized.expand(
        [
            (
                "mean",
                numpy.array([0.1, 0.2, 0.7]),
                numpy.array([-0.2 * numpy.log(0.25), -0.1 * numpy.log(0.8), -0.7 * numpy.log(0.1)]).mean(),
            ),
        ]
    )
    def test_class_weighting(self, reduction: str, class_weight: numpy.ndarray, expected_loss: numpy.ndarray):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = CrossEntropyLoss(
            apply_softmax=False, reduction=reduction, weight=torch.from_numpy(class_weight).float()
        )
        loss_module.to(self.device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    # the formula for cross-entropy loss with label smoothing is -log(prediction) * smooth_target
    # where smooth_target = 1 / label_smoothing + (1 - label_smoothing)
    @parameterized.expand(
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
        ]
    )
    def test_label_smoothing(self, reduction: str, label_smoothing: float, expected_loss: numpy.ndarray):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = CrossEntropyLoss(apply_softmax=False, reduction=reduction, label_smoothing=label_smoothing)
        loss_module.to(self.device)
        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)
