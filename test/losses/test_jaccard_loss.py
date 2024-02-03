""" Tests for the pointtorch.losses.JaccardLoss class. """

import unittest

import hypothesis
from parameterized import parameterized
import numpy
import torch

from pointtorch.losses import JaccardLoss


class TestJaccardLoss(unittest.TestCase):
    """Tests for the pointtorch.losses.JaccardLoss class."""

    def setUp(self):
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    def test_invalid_reduction(self):
        with self.assertRaises(ValueError):
            JaccardLoss(reduction="invalid")

    @parameterized.expand(
        [
            ("mean", False, numpy.array(0.0)),
            ("sum", False, numpy.array(0.0)),
            ("none", False, numpy.array([0.0, 0.0, 0.0])),
            ("mean", True, numpy.array(0.0)),
        ]
    )
    @hypothesis.settings(deadline=None)
    @hypothesis.given(
        apply_softmax=hypothesis.strategies.booleans(),
        epsilon=hypothesis.strategies.floats(allow_nan=False, allow_infinity=False, min_value=0, max_value=1000),
        device=hypothesis.strategies.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")] if torch.cuda.is_available() else [torch.device("cpu")]
        ),
        # power of Jaccard loss should always be between 1 and 2 because above 2, because powers > 2 yield
        # undesirable loss minima
        power=hypothesis.strategies.floats(allow_nan=False, allow_infinity=False, min_value=1, max_value=2),
    )
    def test_correct_prediction(
        self,
        reduction: str,
        generalized: bool,
        expected_loss: numpy.ndarray,
        apply_softmax: bool,
        epsilon: float,
        device: torch.device,
        power: float,
    ):
        if apply_softmax:
            prediction = torch.tensor([[0, 0, 1000], [1000, 0, 0], [0, 1000, 0]], dtype=torch.float, device=device)
        else:
            prediction = torch.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=torch.float, device=device)
        target = torch.tensor([2, 0, 1], dtype=torch.long, device=device)

        loss_module = JaccardLoss(
            apply_softmax=apply_softmax, epsilon=epsilon, power=power, reduction=reduction, generalized=generalized
        )
        loss_module.to(device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_equal(expected_loss, actual_loss)

    @parameterized.expand(
        [
            ("mean", 0, False, numpy.array(1.0)),
            ("sum", 0, False, numpy.array(3.0)),
            ("none", 0, False, numpy.array([1.0, 1.0, 1.0])),
            ("mean", 1, False, numpy.array(2 / 3)),
            ("sum", 1, False, numpy.array(2.0)),
            ("none", 1, False, numpy.array([2 / 3, 2 / 3, 2 / 3])),
            ("mean", 0, True, numpy.array(1.0)),
        ]
    )
    @hypothesis.settings(deadline=None)
    @hypothesis.given(
        apply_softmax=hypothesis.strategies.booleans(),
        device=hypothesis.strategies.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")] if torch.cuda.is_available() else [torch.device("cpu")]
        ),
        # power of Jaccard loss should always be between 1 and 2 because above 2, because powers > 2 yield
        # undesirable loss minima
        power=hypothesis.strategies.floats(allow_nan=False, allow_infinity=False, min_value=1, max_value=2),
    )
    def test_incorrect_prediction(
        self,
        reduction: str,
        epsilon: float,
        generalized: bool,
        expected_loss: numpy.ndarray,
        apply_softmax: bool,
        device: torch.device,
        power: float,
    ):
        if apply_softmax:
            prediction = torch.tensor([[1000, 0, 0], [0, 0, 1000], [0, 1000, 0]], device=device, dtype=torch.float)
        else:
            prediction = torch.tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], device=device, dtype=torch.float)

        target = torch.tensor([1, 0, 2], device=device, dtype=torch.long)

        loss_module = JaccardLoss(
            apply_softmax=apply_softmax, epsilon=epsilon, power=power, reduction=reduction, generalized=generalized
        )
        loss_module.to(device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss)

    @parameterized.expand(
        [
            (
                "sum",
                0,
                1,
                False,
                numpy.array([1 - 0.8 / (0.5 + 1 + 0.6), 1 - 0.25 / (1 + 0.1 + 0.3), 1 - 0.1 / (0.25 + 0.1 + 1)]).sum(),
            ),
            # test power = 2
            (
                "none",
                0,
                2,
                False,
                numpy.array(
                    [
                        1 - 0.8 / (0.5**2 + 0.8**2 + 1**2 - 0.8 + 0.6**2),
                        1 - 0.25 / (0.25**2 + 1**2 - 0.25 + 0.1**2 + 0.3**2),
                        1 - 0.1 / (0.25**2 + 0.1**2 + 0.1**2 + 1**2 - 0.1),
                    ]
                ),
            ),
            # test generalized = True
            (
                "mean",
                0,
                1,
                True,
                numpy.array([1 - (0.8 + 0.25 + 0.1) / (0.5 + 1 + 0.6 + 1 + 0.1 + 0.3 + 0.25 + 0.1 + 1)]),
            ),
        ]
    )
    def test_probabilistic_predictions(
        self, reduction: str, epsilon: float, power: float, generalized: bool, expected_loss: numpy.ndarray
    ):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = JaccardLoss(
            apply_softmax=False, epsilon=epsilon, power=power, reduction=reduction, generalized=generalized
        )
        loss_module.to(self.device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @parameterized.expand(
        [
            (
                "sum",
                0,
                1,
                False,
                numpy.array([1 - 1 / (1 / 3 + 1 + 0), 1 - (1 / 3) / (1 + 1 + 0), 1 - 0 / (1 / 3 + 0 + 1)]).sum(),
            ),
            (
                "none",
                0,
                2,
                False,
                numpy.array(
                    [
                        1 - 1 / ((1 / 3) ** 2 + 1 + 0),
                        1 - (1 / 3) / ((1 / 3) ** 2 + 1 - (1 / 3) + 1 + 0),
                        1 - 0 / ((1 / 3) ** 2 + 0 + 1),
                    ]
                ),
            ),
            (
                "mean",
                0,
                1,
                True,
                numpy.array(
                    [
                        1 - (1 + 1 / 3 + 0) / ((1 / 3 + 1) + (1 + 1) + (1 / 3 + 1)),
                    ]
                ),
            ),
        ]
    )
    def test_raw_logits(
        self, reduction: str, epsilon: float, power: float, generalized: bool, expected_loss: numpy.ndarray
    ):
        prediction = torch.as_tensor(
            [[0, 0, 0], [1000, -1000, -1000], [-1000, 1000, -1000]], device=self.device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = JaccardLoss(
            apply_softmax=True, epsilon=epsilon, generalized=generalized, power=power, reduction=reduction
        )
        loss_module.to(self.device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @parameterized.expand(
        [
            (
                "none",
                0,
                1,
                False,
                numpy.array([0.8, 1.2, 1.0]),
                numpy.array(
                    [
                        1 - 1.2 * 0.8 / (0.8 * 0.5 + 1.2 * 1 + 1.0 * 0.6),
                        1 - 0.8 * 0.25 / (0.8 * 1 + 1.2 * 0.1 + 1 * 0.3),
                        1 - 1.0 * 0.1 / (0.8 * 0.25 + 1.2 * 0.1 + 1 * 1),
                    ]
                ),
            )
        ]
    )
    def test_point_weighting(
        self,
        reduction: str,
        epsilon: float,
        power: float,
        generalized: bool,
        point_weight: numpy.ndarray,
        expected_loss: numpy.ndarray,
    ):
        prediction = torch.as_tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.as_tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = JaccardLoss(
            apply_softmax=False, epsilon=epsilon, generalized=generalized, power=power, reduction=reduction
        )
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
                0,
                False,
                numpy.array([0.1, 0.2, 0.7]),
                numpy.array(
                    [
                        0.1 * (1 - 0.8 / (0.5 + 1 + 0.6)),
                        0.2 * (1 - 0.25 / (1 + 0.1 + 0.3)),
                        0.7 * (1 - 0.1 / (0.25 + 0.1 + 1)),
                    ]
                ).mean(),
            ),
            (
                "sum",
                0,
                False,
                numpy.array([0.1, 0.2, 0.7]),
                numpy.array(
                    [
                        0.1 * (1 - 0.8 / (0.5 + 1 + 0.6)),
                        0.2 * (1 - 0.25 / (1 + 0.1 + 0.3)),
                        0.7 * (1 - 0.1 / (0.25 + 0.1 + 1)),
                    ]
                ).sum(),
            ),
            (
                "none",
                0,
                False,
                numpy.array([0.1, 0.2, 0.7]),
                numpy.array(
                    [
                        0.1 * (1 - 0.8 / (0.5 + 1 + 0.6)),
                        0.2 * (1 - 0.25 / (1 + 0.1 + 0.3)),
                        0.7 * (1 - 0.1 / (0.25 + 0.1 + 1)),
                    ]
                ),
            ),
            (
                "mean",
                0,
                True,
                numpy.array([0.1, 0.2, 0.7]),
                numpy.array(
                    [
                        1
                        - (0.1 * 0.8 + 0.2 * 0.25 + 0.7 * 0.1)
                        / (0.1 * (0.5 + 1 + 0.6) + 0.2 * (1 + 0.1 + 0.3) + 0.7 * (0.25 + 0.1 + 1))
                    ]
                ),
            ),
        ]
    )
    def test_class_weighting(
        self, reduction: str, epsilon: float, generalized: bool, weight: numpy.ndarray, expected_loss: numpy.ndarray
    ):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = JaccardLoss(
            apply_softmax=False,
            epsilon=epsilon,
            power=1,
            reduction=reduction,
            generalized=generalized,
            weight=torch.from_numpy(weight),
        )
        loss_module.to(self.device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)

    @parameterized.expand(
        [
            (
                "none",
                0,
                0.1,
                1,
                numpy.array(
                    [
                        1
                        - (0.5 * 0.1 / 3 + 0.8 * (0.1 / 3 + 1 - 0.1) + 0.6 * 0.1 / 3)
                        / (
                            0.5
                            + 0.8
                            + 0.6
                            + (0.1 / 3 + 1 - 0.1)
                            + 2 * 0.1 / 3
                            - (0.5 * 0.1 / 3 + 0.8 * (0.1 / 3 + 1 - 0.1) + 0.6 * 0.1 / 3)
                        ),
                        1
                        - (0.25 * (0.1 / 3 + 1 - 0.1) + 0.1 * 0.1 / 3 + 0.3 * 0.1 / 3)
                        / (
                            0.25
                            + 0.1
                            + 0.3
                            + (0.1 / 3 + 1 - 0.1)
                            + 2 * 0.1 / 3
                            - (0.25 * (0.1 / 3 + 1 - 0.1) + 0.1 * 0.1 / 3 + 0.3 * 0.1 / 3)
                        ),
                        1
                        - (0.25 * 0.1 / 3 + 0.1 * 0.1 / 3 + 0.1 * (0.1 / 3 + 1 - 0.1))
                        / (
                            0.25
                            + 0.1
                            + 0.1
                            + (0.1 / 3 + 1 - 0.1)
                            + 2 * 0.1 / 3
                            - (0.25 * 0.1 / 3 + 0.1 * 0.1 / 3 + 0.1 * (0.1 / 3 + 1 - 0.1))
                        ),
                    ]
                ),
            )
        ]
    )
    def test_loss_with_smoothened_label_jaccard_loss(
        self, reduction: str, epsilon: float, label_smoothing: float, power: float, expected_loss: numpy.ndarray
    ):
        prediction = torch.tensor(
            [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1], [0.6, 0.3, 0.1]], device=self.device, dtype=torch.float
        )
        target = torch.tensor([1, 0, 2], device=self.device, dtype=torch.long)

        loss_module = JaccardLoss(
            apply_softmax=False, epsilon=epsilon, label_smoothing=label_smoothing, power=power, reduction=reduction
        )
        loss_module.to(self.device)

        actual_loss = loss_module(prediction, target).detach().cpu().numpy()

        numpy.testing.assert_allclose(expected_loss, actual_loss, atol=1e-07)
