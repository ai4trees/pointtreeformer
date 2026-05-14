"""Tests for pointtorch_dev.models.heads.CoarseClassificationHead."""

from typing import cast, Dict, List, Literal, Optional

import numpy as np
import pytest
import torch

from pointtorch_dev.losses.semantic_segmentation import loss_class_weights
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
        class_distribution = np.array([13, 12, 11, 14], dtype=np.int64)

        coarse_classification_head = CoarseClassificationHead(
            input_channels,
            classes_to_aggregate,
            class_to_id,
            class_distribution=class_distribution,
            loss=loss,
            loss_class_weight=loss_class_weight,
        ).to(device)

        prediction = coarse_classification_head(input_features)
        loss_value = coarse_classification_head.compute_loss(prediction, target)

        assert (num_points, len(classes_to_aggregate)) == prediction.shape
        assert loss_value.numel() == 1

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

        assert expected_coarse_id_to_class == coarse_classification_head.id_to_class()
        assert expected_coarse_class_to_id == coarse_classification_head.class_to_id()

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_loss_weighting(self, device: str):  # pylint: disable=too-many-locals
        input_channels = 32
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        classes_to_aggregate = {
            "other": ["terrain", "low vegetation"],
            "tree": ["tree trunk", "tree crown"],
        }

        loss_class_weight: Literal["unweighted", "linear", "square_root"] = "linear"
        prediction = torch.tensor([[10, 9], [10, 0], [0, 10], [0, 10]], device=device, dtype=torch.float)
        coarse_target = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.long)
        class_distribution = np.array([2, 1, 1, 0], dtype=np.int64)
        coarse_class_distribution = np.array([3, 1], dtype=np.int64)

        coarse_classification_head = CoarseClassificationHead(
            input_channels,
            classes_to_aggregate,
            class_to_id,
            class_distribution=class_distribution,
            loss="cross_entropy",
            loss_class_weight=loss_class_weight,
        ).to(device)

        loss_weight = torch.tensor([1, 3], dtype=torch.float)
        loss_weight = loss_weight * coarse_class_distribution.sum() / (loss_weight * coarse_class_distribution).sum()

        expected_loss = (
            loss_weight[coarse_target.cpu()]
            * torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0, 0])
        ).mean()

        loss = coarse_classification_head.compute_loss(prediction, coarse_target)

        np.testing.assert_almost_equal(expected_loss.numpy(), loss.cpu().numpy(), decimal=3)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_unlabeled_class_id(self, device: str):
        input_channels = 32
        class_to_id = {"terrain": 0, "stem": 1, "crown": 2}

        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["stem", "crown"],
        }

        prediction = torch.tensor([[10, 9], [10, 0], [10, 0], [0, 10]], device=device, dtype=torch.float)
        coarse_target = torch.tensor([0, 0, -1, 1], device=device, dtype=torch.long)

        coarse_classification_head = CoarseClassificationHead(
            input_channels,
            classes_to_aggregate,
            class_to_id,
            unlabeled_class_id=-1,
            loss="cross_entropy",
        ).to(device)

        expected_loss = torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0]).mean()

        loss_value = coarse_classification_head.compute_loss(prediction, coarse_target)

        np.testing.assert_almost_equal(expected_loss.numpy(), loss_value.cpu().numpy(), decimal=3)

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

    @pytest.mark.parametrize(
        "use_heterogenous_labels, allow_partial_labels", ((True, True), (True, False), (False, False))
    )
    def test_remap_labels(self, use_heterogenous_labels: bool, allow_partial_labels: bool):
        input_channels = 32
        class_to_id = {"terrain": 0, "understory": 1, "tree stem": 2, "tree crown": 3}
        classes_to_aggregate = {"terrain": ["terrain"], "wood": ["tree stem"], "leaf": ["understory", "tree crown"]}
        class_aggregation_per_labeling_type = {
            "detailed": {
                "terrain": ["terrain"],
                "understory": ["understory"],
                "tree stem": ["tree stem"],
                "tree crown": ["tree crown"],
            },
            "binary": {
                "terrain": ["terrain"],
                "tree": ["tree stem", "tree crown"],
            },
            "wood_leaf": {
                "terrain": ["terrain"],
                "wood": ["tree stem"],
                "leaf": ["understory", "tree crown"],
            },
        }
        class_to_id_per_labeling_type = {
            "detailed": class_to_id,
            "binary": {"terrain": 0, "tree": 1},
            "wood_leaf": {"terrain": 0, "wood": 1, "leaf": 2},
        }

        coarse_classification_head = CoarseClassificationHead(
            input_channels,
            classes_to_aggregate,
            class_to_id,
            allow_partial_labels=allow_partial_labels,
            class_aggregation_per_labeling_type=(
                class_aggregation_per_labeling_type if use_heterogenous_labels else None
            ),
            class_to_id_per_labeling_type=class_to_id_per_labeling_type if use_heterogenous_labels else None,
            unlabeled_class_id=-1,
        )

        batch_indices = torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.long)

        if use_heterogenous_labels:
            target = torch.tensor([0, 3, 0, 1, 0, 1, 2], dtype=torch.long)
            labeling_types = ["detailed", "binary", "wood_leaf"]
            if allow_partial_labels:
                expected_remapped_target = torch.tensor([0, 2, 0, -1, 0, 1, 2], dtype=torch.long)
            else:
                expected_remapped_target = torch.tensor([0, 2, -1, -1, 0, 1, 2], dtype=torch.long)
        else:
            target = torch.tensor([0, 3, 0, 2, 0, 1], dtype=torch.long)
            labeling_types = None
            expected_remapped_target = torch.tensor([0, 2, 0, 1, 0, 2], dtype=torch.long)

        remapped_target = coarse_classification_head.remap_target(target, batch_indices, labeling_types)

        assert torch.equal(remapped_target, expected_remapped_target)

    def test_loss_weighting_with_class_distribution_per_labeling_type(self):
        input_channels = 32
        class_to_id = {"terrain": 0, "stem": 1, "crown": 2}
        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["stem", "crown"],
        }
        class_aggregation_per_labeling_type = {
            "detailed": {
                "terrain": ["terrain"],
                "stem": ["stem"],
                "crown": ["crown"],
            },
            "binary": {
                "terrain": ["terrain"],
                "tree": ["stem", "crown"],
            },
        }
        class_to_id_per_labeling_type = {
            "detailed": class_to_id,
            "binary": {"terrain": 0, "tree": 1},
        }
        class_distribution = np.array([20, 5, 5])
        class_distribution_per_labeling_type = {
            "detailed": class_distribution,
            "binary": np.array([40, 10], dtype=np.int64),
        }

        coarse_classification_head = CoarseClassificationHead(
            input_channels,
            classes_to_aggregate,
            class_to_id,
            class_distribution=class_distribution,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            unlabeled_class_id=-1,
            loss="cross_entropy",
            loss_class_weight="linear",
        )

        coarse_target = torch.tensor([1, 1, 0], dtype=torch.long)
        prediction = torch.tensor([[10, 9], [0, 100], [100, 0]], dtype=torch.float)
        expected_loss_weight = cast(torch.Tensor, loss_class_weights("linear", np.array([60, 20]), "unweighted"))

        expected_loss = torch.tensor(
            [-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[1]) * expected_loss_weight[1], 0, 0]
        ).mean()

        loss_value = coarse_classification_head.compute_loss(prediction, coarse_target)

        np.testing.assert_almost_equal(expected_loss.numpy(), loss_value.cpu().numpy(), decimal=3)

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

    def test_missing_unlabeled_class_id(self):
        input_channels = 32
        class_to_id = {"terrain": 0, "stem": 1, "crown": 2}
        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["stem", "crown"],
        }
        class_aggregation_per_labeling_type = {
            "binary": {
                "terrain": ["terrain"],
                "tree": ["stem", "crown"],
            }
        }
        class_to_id_per_labeling_type = {"binary": {"terrain": 0, "stem": 1, "crown": 2}}

        with pytest.raises(ValueError):
            CoarseClassificationHead(
                input_channels,
                classes_to_aggregate,
                class_to_id,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=-1,
            )

    def test_invalid_class_aggregation_per_labeling_type(self):
        input_channels = 32
        class_to_id = {"terrain": 0, "stem": 1, "crown": 2}
        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["stem", "crown"],
        }
        class_aggregation_per_labeling_type = {
            "binary": {
                "terrain": ["terrain"],
                "tree": ["stem", "invalid_class_name"],
            },
        }
        class_to_id_per_labeling_type = {
            "binary": {"terrain": 0, "tree": 1},
        }

        with pytest.raises(ValueError):
            CoarseClassificationHead(
                input_channels,
                classes_to_aggregate,
                class_to_id,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=-1,
            )

    @pytest.mark.parametrize("invalid_class_id", (-1, 2))
    def test_invalid_class_to_id_per_labeling_type(self, invalid_class_id: int):
        input_channels = 32
        class_to_id = {"terrain": 0, "stem": 1, "crown": 2}
        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["stem", "crown"],
        }
        class_aggregation_per_labeling_type = {
            "binary": {
                "terrain": ["terrain"],
                "tree": ["stem", "crown"],
            },
        }
        class_to_id_per_labeling_type = {
            "binary": {"terrain": 0, "tree": invalid_class_id},
        }

        with pytest.raises(ValueError):
            CoarseClassificationHead(
                input_channels,
                classes_to_aggregate,
                class_to_id,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=-1,
            )

    @pytest.mark.parametrize(
        "pass_class_aggregation_per_labeling_type, pass_class_to_id_per_labeling_type, pass_invalid_class_to_id, "
        + "pass_unlabeled_class_id",
        ((True, False, False, True), (False, True, False, True), (True, True, True, True), (True, True, False, False)),
    )
    def test_invalid_parameter_combination_for_heterogenous_labels(
        self,
        pass_class_aggregation_per_labeling_type: bool,
        pass_class_to_id_per_labeling_type: bool,
        pass_invalid_class_to_id: bool,
        pass_unlabeled_class_id: bool,
    ):
        input_channels = 32
        class_to_id = {"terrain": 0, "stem": 1, "crown": 2}
        classes_to_aggregate = {
            "terrain": ["terrain"],
            "tree": ["stem", "crown"],
        }

        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]]
        if pass_class_aggregation_per_labeling_type:
            class_aggregation_per_labeling_type = {
                "binary": {
                    "terrain": ["terrain"],
                    "tree": ["stem", "crown"],
                },
            }
        else:
            class_aggregation_per_labeling_type = None

        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]]
        if pass_class_to_id_per_labeling_type:
            class_to_id_per_labeling_type = {
                "binary": {"terrain": 0, "tree": 1},
            }
        else:
            class_to_id_per_labeling_type = None

        if pass_unlabeled_class_id:
            unlabeled_class_id = -1
        else:
            unlabeled_class_id = None

        if pass_invalid_class_to_id and class_to_id_per_labeling_type is not None:
            class_to_id_per_labeling_type["wood_leaf"] = {"terrain": 0, "wood": 1, "leaf": 2}

        with pytest.raises(ValueError):
            CoarseClassificationHead(
                input_channels,
                classes_to_aggregate,
                class_to_id,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=unlabeled_class_id,
            )
