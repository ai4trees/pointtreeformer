""" Tests for pointtorch.metrics.instance_segmentation.match_instances. """

import numpy
import torch
import pytest

from pointtorch_dev.metrics.instance_segmentation import match_instances


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
class TestMatchInstances:
    """Tests for pointtorch.metrics.instance_segmentation.match_instances."""

    def test_mixed_predictions(self, device: str):
        target = torch.tensor([0, 2, 2, 2, 1, 3], device=device)
        prediction = torch.tensor([0, 0, 1, 1, 2, -1], device=device)
        invalid_instance_id = -1
        iou_threshold = 0.5

        expected_matched_target_ids = torch.tensor([-1, 2, 1], device=device)
        expected_matched_predicted_ids = torch.tensor([-1, 2, 1, -1], device=device)
        expected_metrics = {
            "iou": torch.tensor([0, 2 / 3, 1], device=device),
            "precision": torch.tensor([0, 1, 1], device=device),
            "recall": torch.tensor([0, 2 / 3, 1], device=device),
        }

        matched_target_ids, matched_predicted_ids, metrics = match_instances(
            prediction, target, invalid_instance_id, iou_threshold
        )

        numpy.testing.assert_array_equal(matched_target_ids.cpu().numpy(), expected_matched_target_ids.cpu().numpy())
        numpy.testing.assert_array_equal(
            matched_predicted_ids.cpu().numpy(), expected_matched_predicted_ids.cpu().numpy()
        )
        for key in expected_metrics:  # pylint: disable=consider-using-dict-items
            numpy.testing.assert_array_equal(metrics[key].cpu().numpy(), expected_metrics[key].cpu().numpy())

    @pytest.mark.parametrize("iou_threshold", [0.5, 0.8])
    def test_all_correct_predictions(self, iou_threshold: float, device: str):
        target = torch.tensor([0, 1, 1, 2, 2], device=device)
        prediction = torch.tensor([0, 1, 1, 2, 2], device=device)
        invalid_instance_id = -1

        expected_matched_target_ids = torch.tensor([0, 1, 2], device=device)
        expected_matched_predicted_ids = torch.tensor([0, 1, 2], device=device)
        expected_metrics = {
            "iou": torch.tensor([1.0, 1.0, 1.0], device=device),
            "precision": torch.tensor([1.0, 1.0, 1.0], device=device),
            "recall": torch.tensor([1.0, 1.0, 1.0], device=device),
        }

        matched_target_ids, matched_predicted_ids, metrics = match_instances(
            prediction, target, invalid_instance_id, iou_threshold
        )

        numpy.testing.assert_array_equal(matched_target_ids.cpu().numpy(), expected_matched_target_ids.cpu().numpy())
        numpy.testing.assert_array_equal(
            matched_predicted_ids.cpu().numpy(), expected_matched_predicted_ids.cpu().numpy()
        )
        for key in expected_metrics:  # pylint: disable=consider-using-dict-items
            numpy.testing.assert_array_equal(metrics[key].cpu().numpy(), expected_metrics[key].cpu().numpy())

    @pytest.mark.parametrize("iou_threshold", [0.5, 0.8])
    def test_all_incorrect_predictions(self, iou_threshold: float, device: str):
        target = torch.tensor([0, 1, 1, 0, 2, 3], device=device)
        prediction = torch.tensor([2, 2, 0, 1, 0, -1], device=device)
        invalid_instance_id = -1
        iou_threshold = 0.5

        expected_matched_target_ids = torch.tensor([-1, -1, -1], device=device)
        expected_matched_predicted_ids = torch.tensor([-1, -1, -1, -1], device=device)
        expected_metrics = {
            "iou": torch.tensor([0.0, 0.0, 0.0], device=device),
            "precision": torch.tensor([0.0, 0.0, 0.0], device=device),
            "recall": torch.tensor([0.0, 0.0, 0.0], device=device),
        }

        matched_target_ids, matched_predicted_ids, metrics = match_instances(
            prediction, target, invalid_instance_id, iou_threshold
        )

        numpy.testing.assert_array_equal(matched_target_ids.cpu().numpy(), expected_matched_target_ids.cpu().numpy())
        numpy.testing.assert_array_equal(
            matched_predicted_ids.cpu().numpy(), expected_matched_predicted_ids.cpu().numpy()
        )
        for key in expected_metrics:  # pylint: disable=consider-using-dict-items
            numpy.testing.assert_array_equal(metrics[key].cpu().numpy(), expected_metrics[key].cpu().numpy())

    def test_value_error_length_mismatch(self, device):
        target = torch.tensor([1, 2, 2, 1, 3], device=device)
        prediction = torch.tensor([1, 1, 2, 2], device=device)

        with pytest.raises(ValueError):
            match_instances(prediction, target)

    def test_value_error_non_consecutive_target_ids(self, device):
        target = torch.tensor([1, 4, 4, 1, 2], device=device)
        prediction = torch.tensor([0, 1, 1, 0, 2], device=device)

        with pytest.raises(ValueError):
            match_instances(prediction, target)

    def test_value_error_non_consecutive_prediction_ids(self, device):
        target = torch.tensor([0, 1, 1, 0, 2], device=device)
        prediction = torch.tensor([1, 4, 4, 1, 2], device=device)

        with pytest.raises(ValueError):
            match_instances(prediction, target)
