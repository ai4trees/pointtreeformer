"""Tests for pointtorch_dev.dataloading.for_ai_net_overlap_based_tile_merging."""

import numpy as np
import pytest

from pointtorch_dev.dataloading import for_ai_net_overlap_based_tile_merging


class TestOverlapBasedTileMergingForAiNet:
    """Tests for pointtorch_dev.dataloading.for_ai_net_overlap_based_tile_merging."""

    @pytest.mark.parametrize("invalid_instance_id", (-1, 0))
    def test_writes_new_instance_when_overlap_score_is_below_threshold(self, invalid_instance_id: int):
        start_instance_id = invalid_instance_id + 1
        full_instance_ids = np.array([0, 0, 0, -1, -1, -1, -1], dtype=np.int64) + start_instance_id
        tile_instance_ids = np.array([1, 2, 2, 2, 1, 1], dtype=np.int64) + start_instance_id
        point_indices = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 1, -1], dtype=np.int64) + start_instance_id

        merged_instance_ids = for_ai_net_overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            merging_threshold=0.4,
            invalid_instance_id=invalid_instance_id,
        )

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    def test_keeps_fully_assigned_tile_unchanged(self):
        full_instance_ids = np.array([0, 0, 1, 1, -1], dtype=np.int64)
        tile_instance_ids = np.array([2, 2, 3, 3], dtype=np.int64)
        point_indices = np.array([0, 1, 2, 3], dtype=np.int64)

        merged_instance_ids = for_ai_net_overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
        )

        np.testing.assert_array_equal(merged_instance_ids, full_instance_ids)

    def test_writes_new_instances_without_previous_prediction(self):
        full_instance_ids = np.array([-1, -1, 0, 0], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 1, 1], dtype=np.int64)
        point_indices = np.array([0, 1, 2, 3], dtype=np.int64)

        expected_merged_instance_ids = np.array([1, 1, 0, 0], dtype=np.int64)

        merged_instance_ids = for_ai_net_overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
        )

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    def test_consecutive_instance_ids(self):
        full_instance_ids = np.full(6, -1, dtype=np.int64)
        tile_instance_ids = np.array([5, -1, 2, 5], dtype=np.int64)
        point_indices = np.array([1, 2, 3, 4], dtype=np.int64)

        expected_merged_instance_ids = np.array([-1, 1, -1, 0, 1, -1], dtype=np.int64)

        merged_instance_ids = for_ai_net_overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
        )

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)
