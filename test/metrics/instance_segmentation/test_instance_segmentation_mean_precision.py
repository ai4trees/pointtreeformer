""" Tests for pointtorch.metrics.instance_segmentation.InstanceSegmentationMeanPrecision. """

import numpy
import pytest
import torch

from pointtorch_dev.metrics.instance_segmentation import InstanceSegmentationMeanPrecision


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
class TestInstanceSegmentationMeanPrecision:
    """Tests for pointtorch.metrics.instance_segmentation.InstanceSegmentationMeanPrecision."""

    @pytest.fixture(autouse=True)
    def metric(self, device: str) -> InstanceSegmentationMeanPrecision:
        return InstanceSegmentationMeanPrecision(invalid_instance_id=-1).to(device)

    def test_mixed_results_no_reduce(self, device: str, metric: InstanceSegmentationMeanPrecision):
        prediction_1 = torch.tensor([1, 1, -1, -1, 0], device=device)
        target_1 = torch.tensor([0, 0, 0, 2, 3], device=device)

        prediction_2 = torch.tensor([0, 2, 0, 0], device=device)
        target_2 = torch.tensor([1, 1, 1, 1], device=device)

        metric.update(prediction_1, target_1)
        metric.update(prediction_2, target_2)

        expected_precisions = numpy.array([3 / 4, 1])

        mean_precision = metric.compute()
        assert mean_precision.item() == pytest.approx(expected_precisions.mean())

    def test_mixed_results_reduce(self, device: str, metric: InstanceSegmentationMeanPrecision):
        prediction_1 = torch.tensor([1, 1, -1, 1, 0], device=device)
        target_1 = torch.tensor([0, 0, 2, 2, 3], device=device)

        prediction_2 = torch.tensor([3, 2, 3, 3], device=device)
        target_2 = torch.tensor([1, 1, 1, 1], device=device)

        metric.update(prediction_1, target_1, reduce=True)
        metric.update(prediction_2, target_2, reduce=True)

        expected_precisions = numpy.array([2 / 3, 1, 1])

        mean_precision = metric.compute()
        assert mean_precision.item() == pytest.approx(expected_precisions.mean())

    def test_all_correct_results(self, device: str, metric: InstanceSegmentationMeanPrecision):
        prediction_1 = torch.tensor([0, 1, 1, 2], device=device)
        target_1 = torch.tensor([1, 2, 2, 0], device=device)

        prediction_2 = torch.tensor([1, 2, 2, 0], device=device)
        targe_2 = torch.tensor([2, 0, 0, 1], device=device)

        metric.update(prediction_1, target_1)
        metric.update(prediction_2, targe_2)

        mean_precision = metric.compute()
        assert mean_precision.item() == 1.0

    def test_all_incorrect_results(self, device: str, metric: InstanceSegmentationMeanPrecision):
        prediction_1 = torch.tensor([0, 1, 2, 2], device=device)
        target_1 = torch.tensor([1, 1, 0, 2], device=device)

        metric.update(prediction_1, target_1)

        mean_precision = metric.compute()
        assert mean_precision.isnan().all()

    def test_value_error_on_length_mismatch(self, device: str, metric: InstanceSegmentationMeanPrecision):
        prediction = torch.tensor([0, 1, 2], device=device)
        target = torch.tensor([0, 1], device=device)

        with pytest.raises(ValueError):
            metric.update(prediction, target)

    def test_reset(self, device: str, metric: InstanceSegmentationMeanPrecision):
        prediction_1 = torch.tensor([0, 1, 2, 2], device=device)
        target_1 = torch.tensor([1, 1, 0, 2], device=device)

        metric.update(prediction_1, target_1)
        metric.reset()

        prediction_1 = torch.tensor([0, 0], device=device)
        target_1 = torch.tensor([0, 0], device=device)

        metric.update(prediction_1, target_1)

        mean_precision = metric.compute()
        assert mean_precision.item() == 1.0
