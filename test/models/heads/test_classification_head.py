"""Tests for pointtorch_dev.models.heads.ClassificationHead."""

import pytest
import torch

from pointtorch_dev.models.heads import ClassificationHead


class TestClassificationHead:
    """Tests for pointtorch_dev.models.heads.ClassificationHead."""

    @pytest.mark.parametrize("loss", ["cross_entropy", "focal", "jaccard"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, loss: str, device: str):
        num_points = 50
        input_channels = 32
        num_classes = 4

        classification_head = ClassificationHead(input_channels, num_classes, loss=loss).to(device)

        input_features = torch.randn((num_points, input_channels), dtype=torch.float, device=device)
        target = torch.randint(0, num_classes, (num_points,), dtype=torch.long, device=device)

        prediction = classification_head(input_features)

        loss = classification_head.compute_loss(prediction, target)

        assert (num_points, num_classes) == prediction.shape
        assert loss.numel() == 1
