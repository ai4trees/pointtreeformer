"""Tests for pointtorch_dev.models.heads.CoarseClassificationHead."""

import pytest
import torch

from pointtorch_dev.models.heads import CoarseClassificationHead


class TestCoarseClassificationHead:
    """Tests for pointtorch_dev.models.heads.CoarseClassificationHead."""

    @pytest.mark.parametrize("loss", ["cross_entropy", "focal", "jaccard"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, loss: str, device: str):
        num_points = 50
        input_channels = 32
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        classes_to_aggregate = {
            "terrain": ["terrain"],
            "low vegetation": ["low vegetation"],
            "tree": ["tree trunk", "tree crown"],
        }

        coarse_classification_head = CoarseClassificationHead(
            input_channels, classes_to_aggregate, class_to_id, loss=loss
        ).to(device)

        input_features = torch.randn((num_points, input_channels), dtype=torch.float, device=device)
        target = torch.randint(0, len(classes_to_aggregate), (num_points,), dtype=torch.long, device=device)

        prediction = coarse_classification_head(input_features)

        loss = coarse_classification_head.compute_loss(prediction, target)

        assert (num_points, len(classes_to_aggregate)) == prediction.shape
        assert loss.numel() == 1

        coarse_id_to_class = coarse_classification_head.id_to_class()

        expected_coarse_id_to_class = {
            0: "terrain",
            1: "low vegetation",
            2: "tree",
        }

        assert expected_coarse_id_to_class == coarse_id_to_class

    def test_invalid_class_name(self):
        input_channels = 32
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        classes_to_aggregate = {
            "terrain": ["terrain"],
            "low vegetation": ["low vegetation"],
            "tree": ["tree trunk", "tree crown"],
            "test": ["test1", "test2"],
        }

        with pytest.raises(ValueError):
            CoarseClassificationHead(input_channels, classes_to_aggregate, class_to_id)

    def test_invalid_class_aggregation(self):
        input_channels = 32
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        classes_to_aggregate = {"low vegetation": ["low vegetation"], "tree": ["tree trunk", "tree crown"]}

        with pytest.raises(ValueError):
            CoarseClassificationHead(input_channels, classes_to_aggregate, class_to_id)
