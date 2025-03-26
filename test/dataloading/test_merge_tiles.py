"""Tests for pointtorch_dev.dataloading.merge_tiles."""

import pytest

import numpy as np

from pointtorch_dev.dataloading import merge_tiles


class TestMergeTiles:
    """Tests for pointtorch_dev.dataloading.merge_tiles."""

    @pytest.mark.parametrize("matching_criterion", ["iou", "overlap_smaller"])
    def test_merge_tiles(self, matching_criterion: str):
        full_instance_ids = np.array([-1, -1, 0, 0, -1, -1, -1, -1, -1, 1, -1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([1, 1, 1, 0, 0, 2, 2, 2, 2, -1], dtype=np.int64)
        point_indices = np.array([1, 2, 3, 5, 6, 7, 8, 9, 10, 11], dtype=np.int64)

        if matching_criterion == "iou":
            expected_merged_instance_ids = np.array([-1, 0, 0, 0, -1, 3, 3, 4, 4, 1, 4, 2, 2, 2], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([-1, 0, 0, 0, -1, 3, 3, 1, 1, 1, 1, 2, 2, 2], dtype=np.int64)

        merged_instance_ids = merge_tiles(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            matching_criterion=matching_criterion,
            matching_threshold=0.3,
        )

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("matching_criterion", ["iou", "overlap_smaller"])
    def test_no_indices_already_assigned(self, matching_criterion: str):
        full_instance_ids = np.array([-1, -1, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([1, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = merge_tiles(
            full_instance_ids, tile_instance_ids, point_indices, matching_criterion=matching_criterion
        )

        expected_merged_instance_ids = np.array([1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("matching_criterion", ["iou", "overlap_smaller"])
    def test_all_indices_already_assigned(self, matching_criterion: str):
        full_instance_ids = np.array([0, 0, 1, 1, 1, 1, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([1, 1, 1, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = merge_tiles(
            full_instance_ids, tile_instance_ids, point_indices, matching_criterion=matching_criterion
        )

        np.testing.assert_array_equal(full_instance_ids, merged_instance_ids)
