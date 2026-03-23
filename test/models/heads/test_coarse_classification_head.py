"""Tests for pointtorch_dev.models.heads.CoarseClassificationHead."""

from typing import Literal

import numpy as np
import pytest
import torch

from pointtorch_dev.models.heads import CoarseClassificationHead


class TestCoarseClassificationHead:
    """Tests for pointtorch_dev.models.heads.CoarseClassificationHead."""

    @pytest.mark.parametrize("loss", ["cross_entropy", "focal", "jaccard"])
    @pytest.mark.parametrize("loss_class_weight", ["unweighted", "square_root", "linear"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(  # pylint: disable=too-many-locals
        self,
        loss: Literal["cross_entropy", "focal", "jaccard"],
        loss_class_weight: Literal["unweighted", "square_root", "linear"],
        device: str,
    ):
        num_points = 50
        input_channels = 32
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        classes_to_aggregate = {
            "terrain": ["terrain"],
            "low vegetation": ["low vegetation"],
            "tree": ["tree trunk", "tree crown"],
        }

        input_features = torch.randn((num_points, input_channels), dtype=torch.float, device=device)
        target = torch.randint(0, len(classes_to_aggregate), (num_points,), dtype=torch.long, device=device)
        class_distribution = np.array([(target == x).sum().cpu() for x in range(len(class_to_id))], dtype=np.int64)

        coarse_classification_head = CoarseClassificationHead(
            input_channels,
            classes_to_aggregate,
            class_to_id,
            class_distribution=class_distribution,
            loss=loss,
            loss_class_weight=loss_class_weight,
        ).to(device)

        prediction = coarse_classification_head(input_features)

        loss = coarse_classification_head.compute_loss(prediction, target)

        assert (num_points, len(classes_to_aggregate)) == prediction.shape
        assert loss.numel() == 1

        coarse_id_to_class = coarse_classification_head.id_to_class()
        coarse_class_to_id = coarse_classification_head.class_to_id()

        expected_coarse_id_to_class = {
            0: "terrain",
            1: "low vegetation",
            2: "tree",
        }
        expected_coarse_class_to_id = {
            "terrain": 0,
            "low vegetation": 1,
            "tree": 2,
        }

        assert expected_coarse_id_to_class == coarse_id_to_class
        assert expected_coarse_class_to_id == coarse_class_to_id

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

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_loss_weighting(self, device: str):  # pylint: disable=too-many-locals
        input_channels = 32
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        classes_to_aggregate = {
            "other": ["terrain", "low vegetation"],
            "tree": ["tree trunk", "tree crown"],
        }

        loss_class_weight: Literal["unweighted", "linear", "square_root"] = "linear"
        prediction = torch.tensor([[10, 9], [10, 0], [10, 0], [10, 0]], device=device, dtype=torch.float)
        target = torch.tensor([0, 0, 1, 2], device=device, dtype=torch.long)
        class_distribution = np.array([2, 1, 1, 0], dtype=np.int64)
        coarse_class_distribution = np.array([3, 1], dtype=np.int64)

        def create_head(
            sampling_class_weight: Literal["unweighted", "linear", "square_root"],
        ) -> CoarseClassificationHead:
            return CoarseClassificationHead(
                input_channels,
                classes_to_aggregate,
                class_to_id,
                class_distribution=class_distribution,
                loss="cross_entropy",
                loss_class_weight=loss_class_weight,
                sampling_class_weight=sampling_class_weight,
            ).to(device)

        coarse_classification_head_unweighted = create_head(sampling_class_weight="unweighted")
        coarse_classification_head_linear = create_head(sampling_class_weight="linear")
        coarse_classification_head_square_root = create_head(sampling_class_weight="square_root")

        loss_weight = torch.tensor([1, 3], dtype=torch.float)
        loss_weight = loss_weight * coarse_class_distribution.sum() / (loss_weight * coarse_class_distribution).sum()

        expected_loss_unweighted = (
            loss_weight[coarse_classification_head_unweighted.class_remapping.cpu()[target.cpu()]]
            * torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0, 0])
        ).mean()

        loss_unweighted = coarse_classification_head_unweighted.compute_loss(
            prediction, target[coarse_classification_head_unweighted.class_remapping]
        )
        loss_linear = coarse_classification_head_linear.compute_loss(
            prediction, target[coarse_classification_head_linear.class_remapping]
        )
        loss_square_root = coarse_classification_head_square_root.compute_loss(
            prediction, target[coarse_classification_head_square_root.class_remapping]
        )

        np.testing.assert_almost_equal(expected_loss_unweighted.numpy(), loss_unweighted.cpu().numpy(), decimal=3)
        assert loss_unweighted.tolist() != loss_linear.tolist() != loss_square_root.tolist()

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_invalid_class_id(self, device: str):
        input_channels = 32
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        classes_to_aggregate = {
            "other": ["terrain", "low vegetation"],
            "tree": ["tree trunk", "tree crown"],
        }

        prediction = torch.tensor([[10, 9], [10, 0], [10, 0], [10, 0]], device=device, dtype=torch.float)
        target = torch.tensor([0, 0, 1, 2], device=device, dtype=torch.long)

        coarse_classification_head = CoarseClassificationHead(
            input_channels,
            classes_to_aggregate,
            class_to_id,
            invalid_class_id=-1,
            loss="cross_entropy",
        ).to(device)

        coarse_target = target[coarse_classification_head.class_remapping]
        coarse_target[2] = -1

        expected_loss = torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0]).mean()

        loss = coarse_classification_head.compute_loss(prediction, coarse_target)

        np.testing.assert_almost_equal(expected_loss.numpy(), loss.cpu().numpy(), decimal=3)

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_missing_class_distribution(self, loss_class_weight: Literal["square_root", "linear"]):
        input_channels = 32
        class_to_id = {"terrain": 0, "tree trunk": 1, "tree crown": 2}

        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["tree trunk", "tree crown"],
        }

        with pytest.raises(ValueError):
            CoarseClassificationHead(
                input_channels, classes_to_aggregate, class_to_id, loss_class_weight=loss_class_weight
            )

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_invalid_class_distribution(self, loss_class_weight: Literal["square_root", "linear"]):
        input_channels = 32
        class_to_id = {"terrain": 0, "tree trunk": 1, "tree crown": 2}

        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["tree trunk", "tree crown"],
        }
        class_distribution = np.array([1, 2, 3, 4], dtype=np.int64)

        with pytest.raises(ValueError):
            CoarseClassificationHead(
                input_channels,
                classes_to_aggregate,
                class_to_id,
                class_distribution=class_distribution,
                loss_class_weight=loss_class_weight,
            )
