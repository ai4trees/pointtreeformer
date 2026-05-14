"""Tests for pointtorch_dev.transforms.RemapClasses."""

from copy import deepcopy
from typing import cast, Dict, List

import numpy as np
import pytest
import torch

from pointtorch_dev.transforms import RemapClasses


class TestRemapClasses:
    """Tests for pointtorch_dev.transforms.RemapClasses."""

    @pytest.fixture
    def full_class_to_id(self):
        return {"terrain": 0, "low vegetation": 1, "stem": 2, "woody branches": 3, "live branches": 4}

    @pytest.fixture
    def class_aggregation_per_labeling_type(self):
        return {
            "full": {
                "terrain": ["terrain"],
                "low vegetation": ["low vegetation"],
                "stem": ["stem"],
                "woody branches": ["woody branches"],
                "live branches": ["live branches"],
            },
            "stem_crown": {
                "terrain": ["terrain"],
                "low vegetation": ["low vegetation"],
                "stem": ["stem"],
                "crown": ["woody branches", "live branches"],
            },
            "wood_leaf": {
                "terrain": ["terrain"],
                "wood": ["stem", "woody branches"],
                "leaf": ["low vegetation", "live branches"],
            },
            "binary": {
                "non-tree": ["terrain", "low vegetation"],
                "tree": ["stem", "woody branches", "live branches"],
            },
        }

    @pytest.fixture
    def class_to_id_per_labeling_type(self):
        return {
            "full": {"terrain": 0, "low vegetation": 1, "stem": 2, "woody branches": 3, "live branches": 4},
            "stem_crown": {"terrain": 0, "low vegetation": 1, "stem": 2, "crown": 3},
            "wood_leaf": {"terrain": 0, "wood": 1, "leaf": 2},
            "binary": {"non-tree": 0, "tree": 1},
        }

    @pytest.mark.parametrize("allow_partial_labels", (True, False))
    @pytest.mark.parametrize("input_type", ("numpy", "torch"))
    @pytest.mark.parametrize("unlabeled_class_id", (-1, -2))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_uniformly_labeled_dataset(
        self,
        allow_partial_labels: bool,
        input_type: str,
        unlabeled_class_id: int,
        device: str,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
    ):
        if device == "cuda" and input_type == "numpy":
            return

        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
            unlabeled_class_id=unlabeled_class_id,
        )

        labels = np.array([0, 1, 2, 0, 2, 3, 4, -1, -1], dtype=np.int64)
        labels[labels == -1] = unlabeled_class_id

        if input_type == "torch":
            labels = torch.from_numpy(labels)

        expected_remapped_labels = np.array([0, 0, 1, 0, 1, 1, 1, -1, -1], dtype=np.int64)
        expected_remapped_labels[expected_remapped_labels == -1] = unlabeled_class_id

        remapped_labels = transform(labels, allow_partial_labels=allow_partial_labels)

        if input_type == "torch":
            remapped_labels = cast(torch.Tensor, remapped_labels).cpu().numpy()

        np.testing.assert_array_equal(remapped_labels, expected_remapped_labels)

        class_distribution_per_labeling_type = {
            "full": np.array([1, 2, 3, 4, 5], dtype=np.int64),
        }

        expected_aggregated_class_distribution = np.array([3, 12], dtype=np.int64)

        aggregated_class_distribution = transform.aggregate_class_distributions(class_distribution_per_labeling_type)

        np.testing.assert_array_equal(aggregated_class_distribution, expected_aggregated_class_distribution)

    @pytest.mark.parametrize("target_level", ("full", "stem_crown", "wood_leaf", "binary"))
    @pytest.mark.parametrize("allow_partial_labels", (True, False))
    @pytest.mark.parametrize("input_type", ("numpy", "torch"))
    @pytest.mark.parametrize("unlabeled_class_id", (-1, -2))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_heterogenously_labeled_dataset_multiple_batch_items(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        target_level: str,
        allow_partial_labels: bool,
        input_type: str,
        unlabeled_class_id: int,
        device: str,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        if device == "cuda" and input_type == "numpy":
            return

        class_aggregation_per_labeling_type = deepcopy(class_aggregation_per_labeling_type)
        class_to_id_per_labeling_type = deepcopy(class_to_id_per_labeling_type)

        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type[target_level] if target_level != "full" else None,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=unlabeled_class_id,
        )

        labels = np.array([1, 3, 4, 0, 1, 0, 1, 2, 3, 0, 1, 2, -1], dtype=np.int64)
        labels[labels == -1] = unlabeled_class_id
        labeling_types = ["full", "binary", "stem_crown", "wood_leaf"]
        batch_indices = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int64)

        if target_level == "full":
            if allow_partial_labels:
                expected_remapped_labels = np.array([1, 3, 4, -1, -1, 0, 1, 2, -1, 0, -1, -1, -1], dtype=np.int64)
            else:
                expected_remapped_labels = np.array([1, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int64)
        elif target_level == "stem_crown":
            if allow_partial_labels:
                expected_remapped_labels = np.array([1, 3, 3, -1, -1, 0, 1, 2, 3, 0, -1, -1, -1], dtype=np.int64)
            else:
                expected_remapped_labels = np.array([1, 3, 3, -1, -1, 0, 1, 2, 3, -1, -1, -1, -1], dtype=np.int64)
        elif target_level == "wood_leaf":
            if allow_partial_labels:
                expected_remapped_labels = np.array([2, 1, 2, -1, -1, 0, 2, 1, -1, 0, 1, 2, -1], dtype=np.int64)
            else:
                expected_remapped_labels = np.array([2, 1, 2, -1, -1, -1, -1, -1, -1, 0, 1, 2, -1], dtype=np.int64)
        elif target_level == "binary":
            if allow_partial_labels:
                expected_remapped_labels = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, -1, -1], dtype=np.int64)
            else:
                expected_remapped_labels = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, -1, -1, -1, -1], dtype=np.int64)

        expected_remapped_labels[expected_remapped_labels == -1] = (  # pylint: disable=possibly-used-before-assignment
            unlabeled_class_id
        )

        if input_type == "torch":
            labels = torch.from_numpy(labels)
            batch_indices = torch.from_numpy(batch_indices)

        remapped_labels = transform(
            labels,
            labeling_types=labeling_types,
            batch_indices=batch_indices,
            allow_partial_labels=allow_partial_labels,
        )

        if input_type == "torch":
            remapped_labels = cast(torch.Tensor, remapped_labels).cpu().numpy()

        np.testing.assert_array_equal(remapped_labels, expected_remapped_labels)

        class_distribution_per_labeling_type = {
            "full": np.array([1, 2, 3, 4, 5], dtype=np.int64),
            "stem_crown": np.array([1, 2, 3, 4], dtype=np.int64),
            "wood_leaf": np.array([1, 2, 3], dtype=np.int64),
            "binary": np.array([1, 2], dtype=np.int64),
        }

        expected_aggregated_class_distribution = None
        if target_level == "full":
            if allow_partial_labels:
                expected_aggregated_class_distribution = np.array([3, 4, 6, 4, 5], dtype=np.int64)
            else:
                expected_aggregated_class_distribution = class_distribution_per_labeling_type["full"]
        elif target_level == "stem_crown":
            if allow_partial_labels:
                expected_aggregated_class_distribution = np.array([3, 4, 6, 13], dtype=np.int64)
            else:
                expected_aggregated_class_distribution = np.array([2, 4, 6, 13], dtype=np.int64)
        elif target_level == "wood_leaf":
            if allow_partial_labels:
                expected_aggregated_class_distribution = np.array([3, 12, 12], dtype=np.int64)
            else:
                expected_aggregated_class_distribution = np.array([2, 9, 10], dtype=np.int64)
        elif target_level == "binary":
            if allow_partial_labels:
                expected_aggregated_class_distribution = np.array([8, 23], dtype=np.int64)
            else:
                expected_aggregated_class_distribution = np.array([7, 21], dtype=np.int64)

        aggregated_class_distribution = transform.aggregate_class_distributions(
            class_distribution_per_labeling_type, allow_partial_labels=allow_partial_labels
        )

        if expected_aggregated_class_distribution is not None:
            np.testing.assert_array_equal(aggregated_class_distribution, expected_aggregated_class_distribution)

    @pytest.mark.parametrize("allow_partial_labels", (True, False))
    @pytest.mark.parametrize("input_type", ("numpy", "torch"))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_heterogenously_labeled_dataset_single_batch_items(
        self,
        allow_partial_labels: bool,
        input_type: str,
        device: str,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        if device == "cuda" and input_type == "numpy":
            return

        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["wood_leaf"],
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
        )

        labels = np.array([0, 1, 2, 3], dtype=np.int64)
        labeling_types = "stem_crown"

        if allow_partial_labels:
            expected_remapped_labels = np.array([0, 2, 1, -1], dtype=np.int64)
        else:
            expected_remapped_labels = np.full(len(labels), fill_value=-1, dtype=np.int64)

        if input_type == "torch":
            labels = torch.from_numpy(labels)

        remapped_labels = transform(labels, labeling_types=labeling_types, allow_partial_labels=allow_partial_labels)

        if input_type == "torch":
            remapped_labels = cast(torch.Tensor, remapped_labels).cpu().numpy()

        np.testing.assert_array_equal(remapped_labels, expected_remapped_labels)

    def test_id_to_class(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
    ):
        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
        )

        assert transform.id_to_class() == {0: "non-tree", 1: "tree"}

    def test_class_to_id(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
    ):
        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
        )

        assert transform.class_to_id() == {"non-tree": 0, "tree": 1}

    def test_requires_batch_indices_for_multiple_labeling_types(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
        )

        with pytest.raises(ValueError):
            transform(torch.tensor([0, 1, 2], dtype=torch.long), labeling_types=["full", "binary"])

    def test_inconsistent_class_distribution_per_labeling_type(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):

        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["stem_crown"],
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
        )
        class_distribution_per_labeling_type = {
            "full": np.ones(len(class_to_id_per_labeling_type["full"]), dtype=np.int64),
            "invalid": np.ones(len(class_to_id_per_labeling_type["full"]), dtype=np.int64),
        }

        with pytest.raises(ValueError):
            transform.aggregate_class_distributions(class_distribution_per_labeling_type)

    def test_invalid_labeling_type(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):

        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["stem_crown"],
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
        )

        with pytest.raises(ValueError):
            transform(np.zeros(2, dtype=np.int64), batch_indices=np.array([0, 1]), labeling_types=["binary", "invalid"])

    def test_missing_labeling_types_for_heterogenous_labels(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
        )

        with pytest.raises(ValueError):
            transform(np.zeros(2, dtype=np.int64))

    def test_invalid_unlabeled_class_id(self, full_class_to_id: Dict[str, int]):
        with pytest.raises(ValueError):
            RemapClasses(full_class_to_id, unlabeled_class_id=3)

    @pytest.mark.parametrize(
        "pass_class_aggregation_per_labeling_type, pass_class_to_id_per_labeling_type", ((True, False), (False, True))
    )
    def test_incomplete_heterogenous_label_parameters(
        self,
        pass_class_aggregation_per_labeling_type: bool,
        pass_class_to_id_per_labeling_type: bool,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
                class_aggregation_per_labeling_type=(
                    class_aggregation_per_labeling_type if pass_class_aggregation_per_labeling_type else None
                ),
                class_to_id_per_labeling_type=(
                    class_to_id_per_labeling_type if pass_class_to_id_per_labeling_type else None
                ),
            )

    def test_mismatched_heterogenous_label_parameter_keys(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        class_to_id_per_labeling_type = {
            key: value for key, value in class_to_id_per_labeling_type.items() if key != "binary"
        }

        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            )

    def test_invalid_class_name_in_target_aggregation(self, full_class_to_id: Dict[str, int]):
        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate={"binary": ["terrain", "invalid_class"]},
            )

    def test_invalid_class_name_in_class_aggregation_per_labeling_type(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        class_aggregation_per_labeling_type = deepcopy(class_aggregation_per_labeling_type)
        class_aggregation_per_labeling_type["binary"] = {
            "non-tree": ["terrain", "low vegetation"],
            "tree": ["stem", "woody branches", "invalid_class"],
        }

        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate=class_aggregation_per_labeling_type["stem_crown"],
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            )

    def test_duplicate_class_name_in_target_aggregation(self, full_class_to_id: Dict[str, int]):
        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate={
                    "non-tree": ["terrain", "low vegetation"],
                    "tree": ["stem", "woody branches", "live branches", "stem"],
                },
            )

    def test_duplicate_class_name_in_class_aggregation_per_labeling_type(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        class_aggregation_per_labeling_type = deepcopy(class_aggregation_per_labeling_type)
        class_aggregation_per_labeling_type["binary"] = {
            "non-tree": ["terrain", "low vegetation"],
            "tree": ["stem", "woody branches", "live branches", "low vegetation"],
        }

        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate=class_aggregation_per_labeling_type["stem_crown"],
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            )

    @pytest.mark.parametrize(
        "class_to_id_mapping",
        (
            {"terrain": 0, "low vegetation": 1, "stem": 2, "woody branches": 3, "invalid": 4},
            {"terrain": 0, "low vegetation": 1, "stem": "2", "crown": 2},
            {"terrain": 0, "low vegetation": 1, "stem": -1, "crown": 2},
            {"terrain": 0, "low vegetation": 1, "stem": 1, "crown": 2},
            {"terrain": 0, "low vegetation": 2, "stem": 3, "crown": 4},
        ),
    )
    def test_invalid_class_to_id_mapping(
        self,
        class_to_id_mapping: Dict[str, int],
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        class_to_id_per_labeling_type["stem_crown"] = class_to_id_mapping

        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate=class_aggregation_per_labeling_type["stem_crown"],
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            )

    def test_incomplete_target_class_aggregation(self, full_class_to_id: Dict[str, int]):
        with pytest.raises(ValueError):
            RemapClasses(
                full_class_to_id,
                classes_to_aggregate={
                    "terrain": ["terrain"],
                    "tree": ["stem", "woody branches", "live branches"],
                },
            )

    def test_inconsistent_class_distribution_length(
        self,
        full_class_to_id: Dict[str, int],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
    ):
        transform = RemapClasses(
            full_class_to_id,
            classes_to_aggregate=class_aggregation_per_labeling_type["binary"],
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
        )

        class_distribution_per_labeling_type = {
            "full": np.array([1, 2, 3, 4, 5], dtype=np.int64),
            "stem_crown": np.array([1, 2, 3], dtype=np.int64),
            "wood_leaf": np.array([1, 2, 3], dtype=np.int64),
            "binary": np.array([1, 2], dtype=np.int64),
        }

        with pytest.raises(ValueError):
            transform.aggregate_class_distributions(class_distribution_per_labeling_type)
