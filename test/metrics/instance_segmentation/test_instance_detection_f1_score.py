"""Tests for pointtorch.metrics.instance_segmentation.InstanceDetectionF1Score."""

from typing import Literal

import numpy as np
import pytest
import torch
from torchmetrics import MetricCollection

from pointtorch_dev.metrics.instance_segmentation import InstanceDetectionF1Score


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
class TestInstanceDetectionF1Score:
    """Tests for pointtorch.metrics.instance_segmentation.InstanceDetectionF1Score."""

    @pytest.fixture(autouse=True)
    def metric(self, device: str) -> InstanceDetectionF1Score:
        return InstanceDetectionF1Score(invalid_instance_id=-1).to(device)

    @pytest.mark.parametrize("invalid_instance_id", (-1, 0))
    def test_mixed_results_no_reduce(self, invalid_instance_id: int, device: str):
        metric = InstanceDetectionF1Score(invalid_instance_id=invalid_instance_id).to(device)

        start_instance_id = invalid_instance_id + 1
        prediction_1 = torch.tensor([1, 1, -1, -1, 0], device=device) + start_instance_id
        target_1 = torch.tensor([0, 0, 0, 2, 3], device=device) + start_instance_id

        prediction_2 = torch.tensor([0, 2, 0, 0], device=device) + start_instance_id
        target_2 = torch.tensor([1, 1, 1, 1], device=device) + start_instance_id

        metric.update(prediction_1, target_1)
        metric.update(prediction_2, target_2)

        expected_true_positives = 2
        expected_false_positives = 1
        expected_false_negatives = 2
        expected_f1_score = (
            2
            * expected_true_positives
            / (2 * expected_true_positives + expected_false_positives + expected_false_negatives)
        )

        f1_score = metric.compute()
        assert f1_score.item() == pytest.approx(expected_f1_score)

    @pytest.mark.parametrize("invalid_instance_id", (-1, 0))
    def test_mixed_results_reduce(self, invalid_instance_id: int, device: str):
        metric = InstanceDetectionF1Score(invalid_instance_id=invalid_instance_id).to(device)

        start_instance_id = invalid_instance_id + 1
        prediction_1 = torch.tensor([1, 1, -1, -1, 0], device=device) + start_instance_id
        target_1 = torch.tensor([0, 0, 0, 2, 3], device=device) + start_instance_id

        prediction_2 = torch.tensor([3, 2, 3, 3], device=device) + start_instance_id
        target_2 = torch.tensor([1, 1, 1, 1], device=device) + start_instance_id

        metric.update(prediction_1, target_1, reduce=True)
        metric.update(prediction_2, target_2, reduce=True)

        expected_true_positives = 3
        expected_false_positives = 1
        expected_false_negatives = 1
        expected_f1_score = (
            2
            * expected_true_positives
            / (2 * expected_true_positives + expected_false_positives + expected_false_negatives)
        )

        f1_score = metric.compute()
        assert f1_score.item() == pytest.approx(expected_f1_score)

    @pytest.mark.parametrize(
        ("average", "expected_f1_score"),
        (("global", 8 / 9), ("per_reduce", np.mean([1, 2 / 3]))),
    )
    def test_average_mode(self, average: Literal["global", "per_reduce"], expected_f1_score: float, device: str):
        metric = InstanceDetectionF1Score(average=average, invalid_instance_id=-1).to(device)

        metric.update(torch.tensor([0, 1, 2], device=device), torch.tensor([0, 1, 2], device=device), reduce=True)
        metric.update(torch.tensor([0, 1], device=device), torch.tensor([0, -1], device=device), reduce=True)

        f1_score = metric.compute()
        assert f1_score.item() == pytest.approx(expected_f1_score)

    @pytest.mark.parametrize("invalid_instance_id", (-1, 0))
    def test_all_correct_results(self, invalid_instance_id: int, device: str):
        metric = InstanceDetectionF1Score(invalid_instance_id=invalid_instance_id).to(device)

        start_instance_id = invalid_instance_id + 1

        prediction_1 = torch.tensor([0, 1, 1, 2], device=device) + start_instance_id
        target_1 = torch.tensor([1, 2, 2, 0], device=device) + start_instance_id

        prediction_2 = torch.tensor([1, 2, 2, 0], device=device) + start_instance_id
        targe_2 = torch.tensor([2, 0, 0, 1], device=device) + start_instance_id

        metric.update(prediction_1, target_1)
        metric.update(prediction_2, targe_2)

        f1_score = metric.compute()
        assert f1_score.item() == 1.0

    @pytest.mark.parametrize("invalid_instance_id", (-1, 0))
    def test_all_incorrect_results(self, invalid_instance_id: int, device: str):
        metric = InstanceDetectionF1Score(invalid_instance_id=invalid_instance_id).to(device)

        start_instance_id = invalid_instance_id + 1

        prediction_1 = torch.tensor([0, 1, 2, 2], device=device) + start_instance_id
        target_1 = torch.tensor([1, 1, 0, 2], device=device) + start_instance_id

        metric.update(prediction_1, target_1)

        f1_score = metric.compute()
        assert f1_score == 0

    @pytest.mark.parametrize("invalid_instance_id", (-1, 0))
    def test_matching_methods(self, invalid_instance_id: int, device: str):
        metric_panoptic_seg = InstanceDetectionF1Score(
            invalid_instance_id=invalid_instance_id, matching_method="panoptic_segmentation"
        ).to(device)
        metric_for_ai_net = InstanceDetectionF1Score(
            invalid_instance_id=invalid_instance_id, matching_method="for_ai_net"
        ).to(device)

        start_instance_id = invalid_instance_id + 1

        target = torch.tensor([0, 0, 0, 0, 1, 1], device=device) + start_instance_id
        prediction = torch.tensor([1, 1, -1, -1, 0, 0], device=device) + start_instance_id

        # "panoptic_segmentation" only matches instances if their IoU is strictly greater than 0.5
        f1_score_panoptic_seg = metric_panoptic_seg(prediction, target)
        assert f1_score_panoptic_seg.item() < 1.0

        # "for_ai_net" matches instances if their IoU is at least 0.5
        f1_score_for_ai_net = metric_for_ai_net(prediction, target)
        assert f1_score_for_ai_net.item() == 1.0

    def test_count_fp_if_matched_with_fn(self, device: str):
        target = torch.tensor([0, 0, 2, 2, 1, 1, 1, 1, 1], device=device)
        prediction = torch.tensor([0, 0, 1, -1, 2, -1, 3, 3, 3], device=device)

        metric_count_fp = InstanceDetectionF1Score(
            matching_method="panoptic_segmentation", count_fp_if_matched_with_fn=True
        ).to(device)
        metric_ignore_fp = InstanceDetectionF1Score(
            matching_method="panoptic_segmentation", count_fp_if_matched_with_fn=False
        ).to(device)

        expected_tp = 2
        expected_fp_count_fp = 2
        expected_fp_ignore_fp = 1
        expected_fn = 1

        assert metric_count_fp(prediction, target).item() == pytest.approx(
            2 * expected_tp / (2 * expected_tp + expected_fp_count_fp + expected_fn)
        )
        assert metric_ignore_fp(prediction, target).item() == pytest.approx(
            2 * expected_tp / (2 * expected_tp + expected_fp_ignore_fp + expected_fn)
        )

    @pytest.mark.parametrize("separate_compute_groups", (True, False))
    def test_metric_collection(self, separate_compute_groups: bool, device: str, mocker):
        metric_panoptic_seg = InstanceDetectionF1Score(matching_method="panoptic_segmentation")
        metric_tree_learn = InstanceDetectionF1Score(matching_method="tree_learn")

        if separate_compute_groups:
            compute_groups = [["panoptic_segmentation"], ["tree_learn"]]
        else:
            compute_groups = [["panoptic_segmentation", "tree_learn"]]

        metric_collection = MetricCollection(
            {
                "panoptic_segmentation": metric_panoptic_seg,
                "tree_learn": metric_tree_learn,
            },
            compute_groups=compute_groups,
        ).to(device)

        spy_1 = mocker.spy(metric_panoptic_seg, "update")
        spy_2 = mocker.spy(metric_tree_learn, "update")

        prediction_1 = torch.tensor([0, 1, 1, 2], device=device)
        target_1 = torch.tensor([1, 2, 2, 0], device=device)

        prediction_2 = torch.tensor([1, 2, 2, 0], device=device)
        targe_2 = torch.tensor([2, 0, 0, 1], device=device)

        metric_collection.update(prediction_1, target_1)
        metric_collection.update(prediction_2, targe_2, reduce=True)

        metrics = metric_collection.compute()

        # if the metrics are in the same compute group, the update method should only be called for one
        # of the metrics
        if separate_compute_groups:
            assert spy_1.call_count + spy_2.call_count == 4
        else:
            assert spy_1.call_count + spy_2.call_count == 2

        assert metrics["panoptic_segmentation"].item() == 1.0
        assert metrics["tree_learn"].item() == 1.0

    def test_value_error_on_length_mismatch(self, device: str, metric: InstanceDetectionF1Score):
        prediction = torch.tensor([0, 1, 2], device=device)
        target = torch.tensor([0, 1], device=device)

        with pytest.raises(ValueError):
            metric.update(prediction, target)

    def test_reset(self, device: str, metric: InstanceDetectionF1Score):
        prediction_1 = torch.tensor([0, 1, 2, 2], device=device)
        target_1 = torch.tensor([1, 1, 0, 2], device=device)

        metric.update(prediction_1, target_1)
        metric.reset()

        prediction_1 = torch.tensor([0, 0], device=device)
        target_1 = torch.tensor([0, 0], device=device)

        metric.update(prediction_1, target_1)

        f1_score = metric.compute()
        assert f1_score.item() == 1.0

    def test_compute_without_update(self, metric: InstanceDetectionF1Score):
        f1_score = metric.compute()

        assert torch.isnan(f1_score).all()

    @pytest.mark.parametrize("invalid_instance_id, unlabeled_instance_id", ((-1, -2), (0, -1)))
    def test_unlabeled_instance_ud(self, invalid_instance_id: int, unlabeled_instance_id: int, device: str):
        metric = InstanceDetectionF1Score(
            invalid_instance_id=invalid_instance_id, unlabeled_instance_id=unlabeled_instance_id
        ).to(device)

        start_instance_id = invalid_instance_id + 1

        prediction = torch.tensor([0, 1, 1, 2, 2, 2], device=device) + start_instance_id
        target = torch.tensor([1, 2, 2, 0, unlabeled_instance_id, unlabeled_instance_id], device=device)
        target[:4] += start_instance_id

        metric.update(prediction, target)

        f1_score = metric.compute()
        assert f1_score.item() == 1.0
