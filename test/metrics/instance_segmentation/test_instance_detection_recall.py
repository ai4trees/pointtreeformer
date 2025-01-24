""" Tests for pointtorch.metrics.instance_segmentation.InstanceDetectionRecall. """

import pytest
import torch

from pointtorch_dev.metrics.instance_segmentation import InstanceDetectionRecall


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
class TestInstanceDetectionRecall:
    """Tests for pointtorch.metrics.instance_segmentation.InstanceDetectionRecall."""

    @pytest.fixture(autouse=True)
    def metric(self, device: str) -> InstanceDetectionRecall:
        return InstanceDetectionRecall(invalid_instance_id=-1).to(device)

    def test_mixed_results_no_reduce(self, device: str, metric: InstanceDetectionRecall):
        prediction_1 = torch.tensor([1, 1, -1, -1, 0], device=device)
        target_1 = torch.tensor([0, 0, 0, 2, 3], device=device)

        prediction_2 = torch.tensor([0, 2, 0, 0], device=device)
        target_2 = torch.tensor([1, 1, 1, 1], device=device)

        metric.update(prediction_1, target_1)
        metric.update(prediction_2, target_2)

        expected_true_positives = 2
        expected_false_negatives = 2
        expected_precision = expected_true_positives / (expected_true_positives + expected_false_negatives)

        recall = metric.compute()
        assert recall.item() == pytest.approx(expected_precision)

    def test_mixed_results_reduce(self, device: str, metric: InstanceDetectionRecall):
        prediction_1 = torch.tensor([1, 1, -1, -1, 0], device=device)
        target_1 = torch.tensor([0, 0, 0, 2, 3], device=device)

        prediction_2 = torch.tensor([3, 2, 3, 3], device=device)
        target_2 = torch.tensor([1, 1, 1, 1], device=device)

        metric.update(prediction_1, target_1, reduce=True)
        metric.update(prediction_2, target_2, reduce=True)

        expected_true_positives = 3
        expected_false_negatives = 1
        expected_precision = expected_true_positives / (expected_true_positives + expected_false_negatives)

        recall = metric.compute()
        assert recall.item() == pytest.approx(expected_precision)

    def test_all_correct_results(self, device: str, metric: InstanceDetectionRecall):
        prediction_1 = torch.tensor([0, 1, 1, 2], device=device)
        target_1 = torch.tensor([1, 2, 2, 0], device=device)

        prediction_2 = torch.tensor([1, 2, 2, 0], device=device)
        targe_2 = torch.tensor([2, 0, 0, 1], device=device)

        metric.update(prediction_1, target_1)
        metric.update(prediction_2, targe_2)

        recall = metric.compute()
        assert recall.item() == 1.0

    def test_all_incorrect_results(self, device: str, metric: InstanceDetectionRecall):
        prediction_1 = torch.tensor([0, 1, 2, 2], device=device)
        target_1 = torch.tensor([1, 1, 0, 2], device=device)

        metric.update(prediction_1, target_1)

        recall = metric.compute()
        assert recall == 0

    def test_value_error_on_length_mismatch(self, device: str, metric: InstanceDetectionRecall):
        prediction = torch.tensor([0, 1, 2], device=device)
        target = torch.tensor([0, 1], device=device)

        with pytest.raises(ValueError):
            metric.update(prediction, target)

    def test_reset(self, device: str, metric: InstanceDetectionRecall):
        prediction_1 = torch.tensor([0, 1, 2, 2], device=device)
        target_1 = torch.tensor([1, 1, 0, 2], device=device)

        metric.update(prediction_1, target_1)
        metric.reset()

        prediction_1 = torch.tensor([0, 0], device=device)
        target_1 = torch.tensor([0, 0], device=device)

        metric.update(prediction_1, target_1)

        recall = metric.compute()
        assert recall.item() == 1.0
