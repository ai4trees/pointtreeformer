"""Tests for pointtorch.metrics.semantic_segmentation.MultiClassStatScores."""

from typing import Optional

import numpy as np
import pytest
from torchmetrics.classification import StatScores
import torch

from pointtorch_dev.metrics.semantic_segmentation import MultiClassStatScores


@pytest.mark.parametrize("average", ("micro", "macro", "weighted", "none"))
@pytest.mark.parametrize("top_k", (1, 2))
@pytest.mark.parametrize("multidim_average", ("global", "samplewise"))
@pytest.mark.parametrize("ignore_index", (None, -1, 0))
@pytest.mark.parametrize("validate_args", (True, False))
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("deterministic", [True, False])
class TestMultiClassStatScores:
    """Tests for pointtorch.metrics.semantic_segmentation.MultiClassStatScores."""

    @pytest.fixture(autouse=True)
    def metric(
        self,
        average: str,
        top_k: int,
        multidim_average: str,
        ignore_index: Optional[int],
        validate_args: bool,
        device: str,
    ) -> MultiClassStatScores:
        return MultiClassStatScores(
            num_classes=5,
            average=average,
            top_k=top_k,
            multidim_average=multidim_average,
            ignore_index=ignore_index,
            validate_args=validate_args,
        ).to(device)

    @pytest.fixture(autouse=True)
    def original_metric(
        self,
        average: str,
        top_k: int,
        multidim_average: str,
        ignore_index: Optional[int],
        validate_args: bool,
        device: str,
    ) -> StatScores:
        return StatScores(
            task="multiclass",
            num_classes=5,
            average=average,
            top_k=top_k,
            multidim_average=multidim_average,
            ignore_index=ignore_index,
            validate_args=validate_args,
        ).to(device)

    def test_metric_result(  # pylint: disable=too-many-locals
        self,
        top_k: int,
        ignore_index: Optional[int],
        multidim_average: str,
        device: str,
        deterministic: bool,
        metric: MultiClassStatScores,
        original_metric: StatScores,
    ):
        batch_size = 2
        num_classes = 5

        torch.use_deterministic_algorithms(deterministic)

        if top_k > 1:
            preds = torch.randn(size=(100, num_classes), device=device)
        else:
            preds = torch.randint(low=0, high=num_classes, size=(100,), device=device)
        target = torch.randint(low=-1 if ignore_index == -1 else 0, high=5, size=(100,), device=device)

        if multidim_average == "samplewise":
            if top_k > 1:
                preds = preds.reshape(batch_size, -1, num_classes)
            else:
                preds = preds.reshape(batch_size, -1)
            target = target.reshape(batch_size, -1)
            preds = preds.moveaxis(0, -1)
            target = target.moveaxis(0, -1)

        metric.update(preds, target)
        original_metric.update(preds, target)

        result = metric._final_state()  # pylint: disable=protected-access
        result_original = original_metric._final_state()  # pylint: disable=protected-access

        for result_val, original_val in zip(result, result_original):
            np.testing.assert_array_equal(original_val.cpu().numpy(), result_val.cpu().numpy())

        torch.use_deterministic_algorithms(False)
