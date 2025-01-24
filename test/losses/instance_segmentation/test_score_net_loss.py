""" Tests for pointtorch.losses.instance_segmentation.ScoreNetLoss. """

from typing import Literal

import numpy
import torch
import pytest

from pointtorch_dev.losses.instance_segmentation import ScoreNetLoss


class TestScoreNetLoss:
    """Tests for pointtorch.losses.instance_segmentation.ScoreNetLoss."""

    @staticmethod
    def _inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
        """Inverses the sigmoid function."""

        return torch.log(x / (1 - x))

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_clip_soft_labels(self, device: str):
        score_net_loss = ScoreNetLoss(lower_threshold=0.25, upper_threshold=0.75)
        iou_scores = torch.tensor([0, 0.9, 0.5, 0.6, 0.2], device=device, dtype=torch.float)
        expected_clipped_scores = numpy.array([0, 1, 0.5, 0.35 / 0.5, 0])
        clipped_scores = score_net_loss.clip_soft_labels(iou_scores)

        numpy.testing.assert_array_almost_equal(expected_clipped_scores, clipped_scores.cpu().numpy())

    @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_target_score_computation_with_clipping(self, reduction: Literal["mean", "sum", "none"], device: str):
        instance_proposal_sizes = torch.tensor([4, 3], device=device, dtype=torch.long)
        target_instance_ids = torch.tensor([2, 0, 1, 1, 1, -1, -1, 2, 2], device=device, dtype=torch.long)
        instance_proposals = torch.tensor([1, 2, 3, 4, 6, 7, 8])
        predicted_scores = self._inverse_sigmoid(torch.tensor([0.75, 0.5], device=device, dtype=torch.float))

        expected_target_scores = numpy.array([1, 0.5], dtype=numpy.float32)
        expected_loss = -1 * numpy.array(
            [
                numpy.log(0.75),
                0.5 * numpy.log(0.5) + 0.5 * numpy.log(0.5),
            ],
            dtype=numpy.float32,
        )
        if reduction == "mean":
            expected_loss = expected_loss.mean()
        elif reduction == "sum":
            expected_loss = expected_loss.sum()

        score_net_loss = ScoreNetLoss(lower_threshold=0.25, upper_threshold=0.75, reduction=reduction)
        loss = score_net_loss(predicted_scores, instance_proposals, instance_proposal_sizes, target_instance_ids)

        target_scores = score_net_loss.compute_target_scores(
            instance_proposals, instance_proposal_sizes, target_instance_ids
        )

        numpy.testing.assert_array_equal(expected_target_scores, target_scores.cpu().numpy())
        numpy.testing.assert_array_almost_equal(expected_loss, loss.cpu().numpy())

    @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_target_score_computation_without_clipping(self, reduction: Literal["mean", "sum", "none"], device: str):
        instance_proposal_sizes = torch.tensor([4, 3], device=device, dtype=torch.long)
        target_instance_ids = torch.tensor([2, 0, 1, 1, 1, -1, -1, 2, 2], device=device, dtype=torch.long)
        instance_proposals = torch.tensor([1, 2, 3, 4, 6, 7, 8])
        predicted_scores = self._inverse_sigmoid(torch.tensor([0.75, 0.5], device=device, dtype=torch.float))

        expected_target_scores = numpy.array([0.75, 0.5], dtype=numpy.float32)
        expected_loss = -1 * numpy.array(
            [
                0.25 * numpy.log(0.25) + 0.75 * numpy.log(0.75),
                0.5 * numpy.log(0.5) + 0.5 * numpy.log(0.5),
            ],
            dtype=numpy.float32,
        )
        if reduction == "mean":
            expected_loss = expected_loss.mean()
        elif reduction == "sum":
            expected_loss = expected_loss.sum()

        score_net_loss = ScoreNetLoss(lower_threshold=0.0, upper_threshold=1.0, reduction=reduction)
        loss = score_net_loss(predicted_scores, instance_proposals, instance_proposal_sizes, target_instance_ids)

        target_scores = score_net_loss.compute_target_scores(
            instance_proposals, instance_proposal_sizes, target_instance_ids
        )

        numpy.testing.assert_array_equal(expected_target_scores, target_scores.cpu().numpy())
        numpy.testing.assert_array_almost_equal(expected_loss, loss.cpu().numpy())
