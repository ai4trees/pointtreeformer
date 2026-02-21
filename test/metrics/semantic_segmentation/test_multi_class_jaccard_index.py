"""Tests for pointtorch.metrics.semantic_segmentation.MultiClassJaccardIndex."""

from typing import Optional

import numpy as np
import pytest
from torchmetrics.classification import JaccardIndex
import torch

from pointtorch_dev.metrics.semantic_segmentation import MultiClassJaccardIndex


@pytest.mark.parametrize("average", ("micro", "macro", "weighted", "none"))
@pytest.mark.parametrize("ignore_index", (None, 0))
@pytest.mark.parametrize("validate_args", (True, False))
@pytest.mark.parametrize("zero_division", (1.0, 0.0))
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("deterministic", [True, False])
class TestMultiClassJaccardIndex:
    """Tests for pointtorch.metrics.semantic_segmentation.MultiClassJaccardIndex."""

    @pytest.fixture(autouse=True)
    def metric(
        self, average: str, ignore_index: Optional[int], validate_args: bool, zero_division: float, device: str
    ) -> MultiClassJaccardIndex:
        return MultiClassJaccardIndex(
            num_classes=5,
            average=average,
            ignore_index=ignore_index,
            validate_args=validate_args,
            zero_division=zero_division,
        ).to(device)

    @pytest.fixture(autouse=True)
    def original_metric(
        self, average: str, ignore_index: Optional[int], validate_args: bool, zero_division: float, device: str
    ) -> JaccardIndex:
        return JaccardIndex(
            task="multiclass",
            num_classes=5,
            average=average,
            ignore_index=ignore_index,
            validate_args=validate_args,
            zero_division=zero_division,
        ).to(device)

    def test_metric_result(
        self,
        average: str,
        device: str,
        deterministic: bool,
        metric: MultiClassJaccardIndex,
        original_metric: JaccardIndex,
    ):
        num_classes = 5

        torch.use_deterministic_algorithms(deterministic)

        preds = torch.randint(low=0, high=num_classes, size=(100,), device=device)
        target = torch.randint(low=0, high=num_classes, size=(100,), device=device)

        # ensure that there is a class without TP, FP and FN to test zero_division
        preds[preds == 1] = 2
        target[target == 1] = 2

        metric.update(preds, target)
        original_metric.update(preds, target)

        result = metric.compute()
        result_original = original_metric.compute()

        np.testing.assert_array_equal(result_original.cpu().numpy(), result.cpu().numpy())

        if average == "none":
            assert len(result) == num_classes

        torch.use_deterministic_algorithms(False)
