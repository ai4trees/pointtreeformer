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
        is_in_overlap = np.array(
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
            is_in_overlap,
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
        is_in_overlap = np.array([False, False, True], dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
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
        is_in_overlap = np.array([False, False, False, True, True], dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
        )

        np.testing.assert_array_equal(full_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("drop_instances_in_overlap", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_completely_in_buffer(
        self,
        drop_instances_in_overlap: bool,
        compute_overlap_only_for_overlapping_area: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([-1, -1, 0, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 1, 1], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_overlap = np.array([True, True, True, False], dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            drop_instances_in_overlap=drop_instances_in_overlap,
            merging_criterion=merging_criterion,
        )

        if drop_instances_in_overlap:
            expected_merged_instance_ids = np.array([-1, -1, 0, 0, -1, -1], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([1, 1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize(
        "compute_overlap_only_for_overlapping_area, points_in_buffer", [(True, True), (True, False), (False, False)]
    )
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_write_resolution_preserve_existing(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        points_in_buffer: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        if points_in_buffer:
            is_in_overlap = np.ones(len(tile_instance_ids), dtype=bool)
        else:
            is_in_overlap = np.zeros(len(tile_instance_ids), dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="preserve_existing",
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("use_soft_overlap", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_write_resolution_probability(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        use_soft_overlap: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        full_instance_probabilities = np.array([0.9, 0.8, 0.9, 0.9, 0.9, 0.5, 0.1, 0.2, 0.3], dtype=np.float64)
        tile_instance_probabilities = np.array([0.8, 0.9, 0.8, 0.8, 0.7, 0.9], dtype=np.float64)
        is_in_overlap = np.array([True, True, False, False, True, True], dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="probability",
            full_instance_probabilities=full_instance_probabilities,
            tile_instance_probabilities=tile_instance_probabilities,
            use_soft_overlap=use_soft_overlap,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 0, 2, 2, 2], dtype=np.int64)
        expected_merged_instance_probabilities = np.array(
            [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.2, 0.3], dtype=np.float64
        )

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)
        # instance probabilities are overwritten in-place by the tile merger
        np.testing.assert_array_equal(full_instance_probabilities, expected_merged_instance_probabilities)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("use_soft_overlap", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_soft_overlaps(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        use_soft_overlap: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([-1, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
        full_instance_probabilities = np.array([0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float64)
        tile_instance_probabilities = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.9, 0.1], dtype=np.float64)
        is_in_overlap = np.array([False, True, True, True, True, True, True], dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="probability",
            full_instance_probabilities=full_instance_probabilities,
            tile_instance_probabilities=tile_instance_probabilities,
            use_soft_overlap=use_soft_overlap,
            merging_threshold=0.5,
        )

        if use_soft_overlap and merging_criterion == "iou":
            # when including points outside the overlap area, the soft score between existing instance 0 and
            # new instance 0 becomes lower than 0.5, so they are not merged in that case
            expected_merged_instance_ids = np.array([3, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize(
        "instance_write_resolution, use_soft_overlap", [("probability", False), ("preserve_existing", True)]
    )
    @pytest.mark.parametrize(
        "pass_full_instance_probabilities, pass_tile_instance_probabilities", [(True, False), (False, True)]
    )
    def test_invalid_configuration_probabilistic_masks(
        self,
        instance_write_resolution: Literal["probability", "preserve_existing"],
        use_soft_overlap: bool,
        pass_full_instance_probabilities: bool,
        pass_tile_instance_probabilities: bool,
    ):
        full_instance_ids = np.array([0, 0, 0, 1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0], dtype=np.int64)
        full_instance_probabilities = None
        tile_instance_probabilities = None
        if pass_full_instance_probabilities:
            full_instance_probabilities = np.array([0.9, 0.8, 0.9, 0.9], dtype=np.float64)
        if pass_tile_instance_probabilities:
            tile_instance_probabilities = np.array([0.8, 0.9], dtype=np.float64)

        is_in_overlap = np.ones(len(tile_instance_ids), dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        with pytest.raises(ValueError):
            overlap_based_tile_merging(
                full_instance_ids,
                tile_instance_ids,
                point_indices,
                is_in_overlap,
                instance_write_resolution=instance_write_resolution,
                full_instance_probabilities=full_instance_probabilities,
                tile_instance_probabilities=tile_instance_probabilities,
                use_soft_overlap=use_soft_overlap,
            )
