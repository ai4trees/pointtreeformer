"""Tests for the collate functions in pointtorch.dataloading."""

from typing import Dict, List, Union

import numpy as np
import pytest
import torch

from pointtorch_dev.dataloading import collate_variable_size_batch, identity_collate


class TestCollateFunctions:
    """Tests for the collate functions in pointtorch.dataloading."""

    def test_collate_variable_size_batch_empty(self):
        with pytest.raises(ValueError):
            collate_variable_size_batch([])

    @pytest.mark.parametrize("input_type", ["numpy", "torch"])
    def test_collate_variable_size_batch(self, input_type: str):
        batch_items: List[Dict[str, Union[str, np.ndarray, torch.Tensor]]]
        if input_type == "numpy":
            batch_items = [
                {
                    "points": np.array([0, 1, 2], dtype=np.float64),
                    "points_not_selected": np.array([11], dtype=np.int64),
                    "dataset_id": "test1",
                    "instance_size_ratios": {0: 0.5, 1: 1.0},
                },
                {
                    "points": np.array([3, 4, 5, 6], dtype=np.float64),
                    "points_not_selected": np.array([7, 9], dtype=np.int64),
                    "dataset_id": "test2",
                    "instance_size_ratios": {0: 0.75, 1: 0.5, 2: 1.0},
                },
            ]
        else:
            batch_items = [
                {
                    "points": torch.tensor([0, 1, 2], dtype=torch.double),
                    "points_not_selected": torch.tensor([11], dtype=torch.long),
                    "dataset_id": "test1",
                    "instance_size_ratios": {0: 0.5, 1: 1.0},
                },
                {
                    "points": torch.tensor([3, 4, 5, 6], dtype=torch.double),
                    "points_not_selected": torch.tensor([7, 9], dtype=torch.long),
                    "dataset_id": "test2",
                    "instance_size_ratios": {0: 0.75, 1: 0.5, 2: 1.0},
                },
            ]
        batch = collate_variable_size_batch(batch_items)

        assert isinstance(batch["points"], torch.Tensor)
        np.testing.assert_array_equal(np.arange(7, dtype=np.float64), batch["points"])
        np.testing.assert_array_equal(np.array([0] * 3 + [1] * 4, dtype=np.int64), batch["batch_indices"])
        np.testing.assert_array_equal(np.array([3, 4], dtype=np.int64), batch["point_cloud_sizes"])
        np.testing.assert_array_equal(np.array([11, 7, 9], dtype=np.int64), batch["points_not_selected"])
        assert batch["dataset_id"] == ["test1", "test2"]
        assert batch["instance_size_ratios"] == [{0: 0.5, 1: 1.0}, {0: 0.75, 1: 0.5, 2: 1.0}]

    def test_identity_collate(self):
        batch_items = [
            {"points": np.ndarray([0, 1, 2], dtype=np.float64)},
            {"points": np.ndarray([2, 3, 4, 5], dtype=np.float64)},
        ]
        batch = identity_collate(batch_items)

        np.testing.assert_array_equal(batch[0]["points"], batch_items[0]["points"])
        np.testing.assert_array_equal(batch[1]["points"], batch_items[1]["points"])
