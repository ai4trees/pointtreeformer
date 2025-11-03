"""Tests for pointtorch_dev.models.heads.ClassificationHead."""

from typing import Literal

import numpy as np
import pytest
import torch

from pointtorch_dev.models.heads import ClassificationHead


class TestClassificationHead:
    """Tests for pointtorch_dev.models.heads.ClassificationHead."""

    @pytest.mark.parametrize("loss", ["cross_entropy", "focal", "jaccard"])
    @pytest.mark.parametrize("loss_class_weight", ["unweighted", "square_root", "linear"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(
        self,
        loss: Literal["cross_entropy", "focal", "jaccard"],
        loss_class_weight: Literal["unweighted", "square_root", "linear"],
        device: str,
    ):
        num_points = 50
        input_channels = 32
        num_classes = 4

        input_features = torch.randn((num_points, input_channels), dtype=torch.float, device=device)
        target = torch.randint(0, num_classes, (num_points,), dtype=torch.long, device=device)
        class_distribution = np.array([(target == x).sum().cpu() for x in range(num_classes)], dtype=np.int64)

        classification_head = ClassificationHead(
            input_channels,
            num_classes,
            class_distribution=class_distribution,
            loss=loss,
            loss_class_weight=loss_class_weight,
        ).to(device)

        prediction = classification_head(input_features)

        loss = classification_head.compute_loss(prediction, target)

        assert (num_points, num_classes) == prediction.shape
        assert loss.numel() == 1

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_loss_weighting(self, device: str):  # pylint: disable=too-many-locals
        input_channels = 32
        num_classes = 2

        loss_class_weight: Literal["unweighted", "linear", "square_root"] = "linear"
        prediction = torch.tensor([[9, 10], [0, 10], [0, 10], [0, 10]], device=device, dtype=torch.float)
        target = torch.tensor([0, 1, 1, 1], device=device, dtype=torch.long)
        class_distribution = np.array([1, 3], dtype=np.int64)

        def create_head(sampling_class_weight: Literal["unweighted", "linear", "square_root"]) -> ClassificationHead:
            return ClassificationHead(
                input_channels,
                num_classes,
                class_distribution=class_distribution,
                loss="cross_entropy",
                loss_class_weight=loss_class_weight,
                sampling_class_weight=sampling_class_weight,
            ).to(device)

        classification_head_unweighted = create_head(sampling_class_weight="unweighted")
        classification_head_linear = create_head(sampling_class_weight="linear")
        classification_head_square_root = create_head(sampling_class_weight="square_root")

        loss_weight = torch.tensor([3, 1], dtype=torch.float)
        loss_weight = loss_weight * class_distribution.sum() / (loss_weight * class_distribution).sum()

        expected_loss_unweighted = (
            loss_weight[target.cpu()]
            * torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0, 0])
        ).mean()

        loss_unweighted = classification_head_unweighted.compute_loss(prediction, target)
        loss_linear = classification_head_linear.compute_loss(prediction, target)
        loss_square_root = classification_head_square_root.compute_loss(prediction, target)

        np.testing.assert_almost_equal(expected_loss_unweighted.numpy(), loss_unweighted.cpu().numpy(), decimal=3)
        assert loss_unweighted.tolist() != loss_linear.tolist() != loss_square_root.tolist()

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_invalid_class_id(self, device: str):
        input_channels = 32
        num_classes = 2

        prediction = torch.tensor([[9, 10], [0, 10], [0, 10], [0, 10]], device=device, dtype=torch.float)
        target = torch.tensor([0, 1, -1, 1], device=device, dtype=torch.long)

        classification_head = ClassificationHead(
            input_channels,
            num_classes,
            invalid_class_id=-1,
            loss="cross_entropy",
        ).to(device)

        expected_loss = torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0]).mean()

        loss = classification_head.compute_loss(prediction, target)

        np.testing.assert_almost_equal(expected_loss.numpy(), loss.cpu().numpy(), decimal=3)

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_missing_class_distribution(self, loss_class_weight: Literal["square_root", "linear"]):
        input_channels = 32
        num_classes = 2
        with pytest.raises(ValueError):
            ClassificationHead(input_channels, num_classes, loss_class_weight=loss_class_weight)

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_invalid_class_distribution(self, loss_class_weight: Literal["square_root", "linear"]):
        input_channels = 32
        num_classes = 2
        class_distribution = np.array([1, 2, 3], dtype=np.int64)
        with pytest.raises(ValueError):
            ClassificationHead(
                input_channels, num_classes, class_distribution=class_distribution, loss_class_weight=loss_class_weight
            )
