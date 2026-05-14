"""Tests for pointtorch_dev.models.heads.ClassificationHead."""

from typing import Dict, List, Literal, Optional

import numpy as np
import pytest
import torch

from pointtorch_dev.models.heads import ClassificationHead


class TestClassificationHead:
    """Tests for pointtorch_dev.models.heads.ClassificationHead."""

    @pytest.fixture
    def class_to_id(self) -> Dict[str, int]:
        return {"terrain": 0, "understory": 1, "stem": 2, "crown": 3}

    @pytest.fixture
    def class_to_id_per_labeling_type(self, class_to_id: Dict[str, int]) -> Dict[str, Dict[str, int]]:
        return {
            "detailed": class_to_id,
            "binary": {"terrain": 0, "tree": 1},
        }

    @pytest.fixture
    def class_aggregation_per_labeling_type(self) -> Dict[str, Dict[str, List[str]]]:
        return {
            "detailed": {
                "terrain": ["terrain"],
                "understory": ["understory"],
                "stem": ["stem"],
                "crown": ["crown"],
            },
            "binary": {
                "terrain": ["terrain"],
                "tree": ["understory", "stem", "crown"],
            },
        }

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
        class_to_id = {"terrain": 0, "tree stem": 1, "tree crown": 2}

        input_features = torch.randn((num_points, input_channels), dtype=torch.float, device=device)
        target = torch.randint(0, len(class_to_id), (num_points,), dtype=torch.long, device=device)
        class_distribution = np.array([(target == x).sum().cpu() for x in range(len(class_to_id))], dtype=np.int64)

        classification_head = ClassificationHead(
            input_channels,
            class_to_id,
            class_distribution=class_distribution,
            loss=loss,
            loss_class_weight=loss_class_weight,
        ).to(device)

        prediction = classification_head(input_features)
        loss_value = classification_head.compute_loss(prediction, target)

        assert (num_points, len(class_to_id)) == prediction.shape
        assert loss_value.numel() == 1

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_loss_weighting(self, device: str):  # pylint: disable=too-many-locals
        input_channels = 32
        class_to_id = {"terrain": 0, "tree": 1}

        loss_class_weight: Literal["unweighted", "linear", "square_root"] = "linear"
        prediction = torch.tensor([[9, 10], [0, 10], [0, 10], [0, 10]], device=device, dtype=torch.float)
        target = torch.tensor([0, 1, 1, 1], device=device, dtype=torch.long)
        class_distribution = np.array([1, 3], dtype=np.int64)

        classification_head = ClassificationHead(
            input_channels,
            class_to_id,
            class_distribution=class_distribution,
            loss="cross_entropy",
            loss_class_weight=loss_class_weight,
        ).to(device)

        loss_weight = torch.tensor([3, 1], dtype=torch.float)
        loss_weight = loss_weight * class_distribution.sum() / (loss_weight * class_distribution).sum()

        expected_loss = (
            loss_weight[target.cpu()]
            * torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0, 0])
        ).mean()

        loss = classification_head.compute_loss(prediction, target)

        np.testing.assert_almost_equal(expected_loss.numpy(), loss.cpu().numpy(), decimal=3)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_loss_weighting_with_heterogenous_labels(
        self,
        device: str,
        class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):  # pylint: disable=too-many-locals
        input_channels = 32
        class_distribution_per_labeling_type = {
            "detailed": np.array([1, 1, 1, 1], dtype=np.int64),
            "binary": np.array([2, 3], dtype=np.int64),
        }

        prediction = torch.tensor(
            [[9, 10, 0, 0], [0, 10, 9, 0], [0, 9, 10, 0], [0, 0, 9, 10]],
            device=device,
            dtype=torch.float,
        )
        target = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.long)

        classification_head = ClassificationHead(
            input_channels,
            class_to_id,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            loss="cross_entropy",
            loss_class_weight="linear",
            unlabeled_class_id=-1,
        ).to(device)

        # Only source classes that map unambiguously to detailed classes contribute to the aggregated distribution.
        aggregated_class_distribution = torch.tensor([3, 1, 1, 1], dtype=torch.long, device=device)
        loss_weight = torch.tensor([1 / 3, 1, 1, 1], dtype=torch.float, device=device)
        loss_weight = (
            loss_weight
            * aggregated_class_distribution.sum()
            / (loss_weight * aggregated_class_distribution.float()).sum()
        )

        expected_loss = (
            loss_weight[target] * torch.nn.functional.cross_entropy(prediction, target, reduction="none")
        ).mean()

        loss = classification_head.compute_loss(prediction, target)

        np.testing.assert_almost_equal(expected_loss.cpu().numpy(), loss.cpu().numpy(), decimal=3)

    @pytest.mark.parametrize(
        "use_heterogenous_labels, allow_partial_labels", ((True, True), (True, False), (False, False))
    )
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_remap_target(
        self,
        use_heterogenous_labels: bool,
        allow_partial_labels: bool,
        device: str,
        class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):  # pylint: disable=too-many-locals
        input_channels = 32
        if use_heterogenous_labels:
            selected_class_aggregation_per_labeling_type = class_aggregation_per_labeling_type
            selected_class_to_id_per_labeling_type = class_to_id_per_labeling_type
        else:
            selected_class_aggregation_per_labeling_type = None
            selected_class_to_id_per_labeling_type = None

        classification_head = ClassificationHead(
            input_channels,
            class_to_id,
            allow_partial_labels=allow_partial_labels,
            class_aggregation_per_labeling_type=selected_class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=selected_class_to_id_per_labeling_type,
            unlabeled_class_id=-1,
        ).to(device)

        target = torch.tensor([0, 1, 2, 3, 0, 1, 1], device=device, dtype=torch.long)
        batch_indices = torch.tensor([0, 0, 0, 0, 1, 1, 1], device=device, dtype=torch.long)
        labeling_types = ["detailed", "binary"]

        if use_heterogenous_labels:
            if allow_partial_labels:
                expected_remapped_target = np.array([0, 1, 2, 3, 0, -1, -1], dtype=np.int64)
            else:
                expected_remapped_target = np.array([0, 1, 2, 3, -1, -1, -1], dtype=np.int64)
        else:
            expected_remapped_target = target.cpu().numpy()

        remapped_target = classification_head.remap_target(target, batch_indices, labeling_types=labeling_types)

        np.testing.assert_array_equal(remapped_target.cpu().numpy(), expected_remapped_target)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_unlabeled_class_id(self, device: str):
        input_channels = 32
        class_to_id = {"terrain": 0, "tree": 1}

        prediction = torch.tensor([[9, 10], [0, 10], [0, 10], [0, 10]], device=device, dtype=torch.float)
        target = torch.tensor([0, 1, -1, 1], device=device, dtype=torch.long)

        classification_head = ClassificationHead(
            input_channels,
            class_to_id,
            unlabeled_class_id=-1,
            loss="cross_entropy",
        ).to(device)

        expected_loss = torch.tensor([-torch.log(torch.nn.functional.softmax(prediction[0].cpu())[0]), 0, 0]).mean()

        loss_value = classification_head.compute_loss(prediction, target)

        np.testing.assert_almost_equal(expected_loss.numpy(), loss_value.cpu().numpy(), decimal=3)

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_missing_class_distribution(self, loss_class_weight: Literal["square_root", "linear"]):
        input_channels = 32
        class_to_id = {"terrain": 0, "tree": 1}
        with pytest.raises(ValueError):
            ClassificationHead(input_channels, class_to_id, loss_class_weight=loss_class_weight)

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_missing_class_distribution_for_heterogenous_labels(
        self,
        loss_class_weight: Literal["square_root", "linear"],
        class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        input_channels = 32

        with pytest.raises(ValueError):
            ClassificationHead(
                input_channels,
                class_to_id,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                loss_class_weight=loss_class_weight,
                unlabeled_class_id=-1,
            )

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_class_distribution_per_labeling_type_without_heterogenous_labels(
        self, loss_class_weight: Literal["square_root", "linear"]
    ):
        input_channels = 32
        class_to_id = {"terrain": 0, "tree": 1}

        with pytest.raises(ValueError):
            ClassificationHead(
                input_channels,
                class_to_id,
                class_distribution_per_labeling_type={"full": np.array([1, 2], dtype=np.int64)},
                loss_class_weight=loss_class_weight,
            )

    @pytest.mark.parametrize("loss_class_weight", ["square_root", "linear"])
    def test_invalid_class_distribution(self, loss_class_weight: Literal["square_root", "linear"]):
        input_channels = 32
        class_to_id = {"terrain": 0, "tree": 1}
        class_distribution = np.array([1, 2, 3], dtype=np.int64)
        with pytest.raises(ValueError):
            ClassificationHead(
                input_channels, class_to_id, class_distribution=class_distribution, loss_class_weight=loss_class_weight
            )

    def test_invalid_class_aggregation_per_labeling_type(
        self,
        class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        input_channels = 32
        class_aggregation_per_labeling_type = {
            labeling_type: {class_name: class_names.copy() for class_name, class_names in class_aggregation.items()}
            for labeling_type, class_aggregation in class_aggregation_per_labeling_type.items()
        }
        class_aggregation_per_labeling_type["binary"]["tree"] = ["stem", "invalid_class"]

        with pytest.raises(ValueError):
            ClassificationHead(
                input_channels,
                class_to_id,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=-1,
            )

    @pytest.mark.parametrize("invalid_class_id", (-1, 2))
    def test_invalid_class_to_id_per_labeling_type(
        self,
        invalid_class_id: int,
        class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        input_channels = 32
        class_to_id_per_labeling_type = {
            labeling_type: class_to_id.copy() for labeling_type, class_to_id in class_to_id_per_labeling_type.items()
        }
        class_to_id_per_labeling_type["binary"]["tree"] = invalid_class_id

        with pytest.raises(ValueError):
            ClassificationHead(
                input_channels,
                class_to_id,
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=-1,
            )

    @pytest.mark.parametrize(
        "pass_class_aggregation_per_labeling_type, pass_class_to_id_per_labeling_type, pass_invalid_class_to_id, "
        + " pass_unlabeled_class_id",
        ((True, False, False, True), (False, True, False, True), (True, True, True, True), (True, True, False, False)),
    )
    def test_invalid_parameter_combination_for_heterogenous_labels(
        self,
        pass_class_aggregation_per_labeling_type: bool,
        pass_class_to_id_per_labeling_type: bool,
        pass_invalid_class_to_id: bool,
        pass_unlabeled_class_id: bool,
        class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        input_channels = 32

        selected_class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]]
        if pass_class_aggregation_per_labeling_type:
            selected_class_aggregation_per_labeling_type = class_aggregation_per_labeling_type
        else:
            selected_class_aggregation_per_labeling_type = None

        selected_class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]]
        if pass_class_to_id_per_labeling_type:
            selected_class_to_id_per_labeling_type = class_to_id_per_labeling_type.copy()
        else:
            selected_class_to_id_per_labeling_type = None
        if pass_unlabeled_class_id:
            unlabeled_class_id = -1
        else:
            unlabeled_class_id = None

        if pass_invalid_class_to_id and selected_class_to_id_per_labeling_type is not None:
            selected_class_to_id_per_labeling_type["invalid"] = {"terrain": 0}

        with pytest.raises(ValueError):
            ClassificationHead(
                input_channels,
                class_to_id,
                class_aggregation_per_labeling_type=selected_class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=selected_class_to_id_per_labeling_type,
                unlabeled_class_id=unlabeled_class_id,
            )
