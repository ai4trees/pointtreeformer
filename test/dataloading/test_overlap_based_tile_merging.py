"""Tests for pointtorch_dev.dataloading.overlap_based_tile_merging."""

from typing import Literal

import pytest

import numpy as np

from pointtorch_dev.dataloading import overlap_based_tile_merging


class TestOverlapBasedTileMerging:
    """Tests for pointtorch_dev.dataloading.overlap_based_tile_merging."""

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_overlap_based_tile_merging(
        self, compute_overlap_only_for_overlapping_area: bool, merging_criterion: Literal["iou", "overlap_smaller"]
    ):
        full_instance_ids = np.array([-1, -1, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, 1, -1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([1, 1, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, -1], dtype=np.int64)
        point_indices = np.array([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64)
        is_in_buffer = np.array(
            [False, True, True, False, False, False, False, False, False, False, True, True, True], dtype=bool
        )

        if merging_criterion == "iou":
            expected_merged_instance_ids = np.array(
                [-1, 0, 0, 0, 0, 0, 0, -1, 3, 3, 4, 4, 1, 4, 2, 2, 2], dtype=np.int64
            )
        else:
            expected_merged_instance_ids = np.array(
                [-1, 0, 0, 0, 0, 0, 0, -1, 3, 3, 1, 1, 1, 1, 2, 2, 2], dtype=np.int64
            )

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            merging_threshold=0.9 if compute_overlap_only_for_overlapping_area else 0.3,
        )

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_no_indices_already_assigned(
        self, compute_overlap_only_for_overlapping_area: bool, merging_criterion: Literal["iou", "overlap_smaller"]
    ):
        full_instance_ids = np.array([-1, -1, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([1, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_buffer = np.array([False, False, True], dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
        )

        expected_merged_instance_ids = np.array([1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_all_indices_already_assigned(
        self, compute_overlap_only_for_overlapping_area: bool, merging_criterion: Literal["iou", "overlap_smaller"]
    ):
        full_instance_ids = np.array([0, 0, 1, 1, 1, 1, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([1, 1, 1, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_buffer = np.array([False, False, False, True, True], dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
        )

        np.testing.assert_array_equal(full_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_completely_in_buffer(
        self, compute_overlap_only_for_overlapping_area: bool, merging_criterion: Literal["iou", "overlap_smaller"]
    ):
        full_instance_ids = np.array([-1, -1, 0, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 1, 1], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_buffer = np.array([True, True, True, False], dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
        )

        expected_merged_instance_ids = np.array([-1, -1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize(
        "compute_overlap_only_for_overlapping_area, points_in_buffer", [(True, True), (True, False), (False, False)]
    )
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_assigned_indices_not_overwritten(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        points_in_buffer: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        if points_in_buffer:
            is_in_buffer = np.ones(len(tile_instance_ids), dtype=bool)
        else:
            is_in_buffer = np.zeros(len(tile_instance_ids), dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)
