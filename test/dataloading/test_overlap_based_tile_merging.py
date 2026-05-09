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
            [False, True, True, True, True, True, False, False, False, False, True, True, True], dtype=bool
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
            discard_buffer_threshold=None,
            allow_multiple_matches=False,
        )

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("allow_multiple_matches", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_no_indices_already_assigned(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        allow_multiple_matches: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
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
            discard_buffer_threshold=None,
            allow_multiple_matches=allow_multiple_matches,
        )

        expected_merged_instance_ids = np.array([1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("allow_multiple_matches", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_all_indices_already_assigned(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        allow_multiple_matches: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 1, 1, 1, 1, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([1, 1, 1, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_overlap = np.array([True, True, True, True, True], dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            discard_buffer_threshold=None,
            allow_multiple_matches=allow_multiple_matches,
        )

        np.testing.assert_array_equal(full_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_completely_in_overlap(
        self,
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
            merging_criterion=merging_criterion,
            discard_buffer_threshold=None,
            allow_multiple_matches=False,
            merging_threshold=0.4,
        )

        expected_merged_instance_ids = np.array([1, 1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_write_resolution_preserve_existing(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_overlap = np.ones(len(tile_instance_ids), dtype=bool)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="preserve_existing",
            discard_buffer_threshold=None,
            allow_multiple_matches=False,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("allow_multiple_matches", (True, False))
    @pytest.mark.parametrize("use_soft_overlap", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_write_resolution_probability(
        self,
        compute_overlap_only_for_overlapping_area: bool,
        allow_multiple_matches: bool,
        use_soft_overlap: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 0, -1, 1, 1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        full_instance_probabilities = np.array([0.9, 0.8, 0.9, 0, 0.9, 0.5, 0.1, 0.2, 0.3], dtype=np.float64)
        tile_instance_probabilities = np.array([0.8, 0.9, 0.8, 0.8, 0.7, 0.9], dtype=np.float64)
        is_in_overlap = np.array([True, True, True, False, True, True], dtype=bool)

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
            allow_multiple_matches=allow_multiple_matches,
            discard_buffer_threshold=None,
            merging_threshold=0.4,
        )

        if allow_multiple_matches and merging_criterion == "overlap_smaller":
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 0, 2, 2, 2], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 0, 2, 2, 2], dtype=np.int64)

        expected_merged_instance_probabilities = np.array(
            [0.9, 0.9, 0.9, 0.8, 0.9, 0.9, 0.1, 0.2, 0.3], dtype=np.float64
        )

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)
        # instance probabilities are overwritten in-place by the tile merger
        np.testing.assert_array_equal(full_instance_probabilities, expected_merged_instance_probabilities)

    def test_instance_write_resolution_preserve_existing_updates_probabilities(self):
        full_instance_ids = np.array([-1, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0], dtype=np.int64)
        point_indices = np.array([1, 2], dtype=np.int64)
        is_in_overlap = np.array([False, False], dtype=bool)
        full_instance_probabilities = np.zeros(4, dtype=np.float64)
        tile_instance_probabilities = np.array([0.8, 0.6], dtype=np.float64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_write_resolution="preserve_existing",
            full_instance_probabilities=full_instance_probabilities,
            tile_instance_probabilities=tile_instance_probabilities,
            use_soft_overlap=True,
            discard_buffer_threshold=None,
        )

        np.testing.assert_array_equal(merged_instance_ids, np.array([-1, 0, 0, -1], dtype=np.int64))
        np.testing.assert_array_equal(full_instance_probabilities, np.array([0.0, 0.8, 0.6, 0.0], dtype=np.float64))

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
            discard_buffer_threshold=None,
            allow_multiple_matches=False,
        )

        if use_soft_overlap and merging_criterion == "iou":
            # when including points outside the overlap area, the soft score between existing instance 0 and
            # new instance 0 becomes lower than 0.5, so they are not merged in that case
            expected_merged_instance_ids = np.array([3, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    def test_allow_multiple_matches(self):
        # instance 0 in tile should merge instance 0 and 1
        # instance 2 in tile should merge with instance 1, which was merged into 0 previously
        # instance 3 in tile should merge with instance 1 and 2
        full_instance_ids = np.array([0, 0, 1, 1, -1, 1, -1, 1, 1, 2, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 2, 2, 3, 3, 3, 3], dtype=np.int64)
        is_in_overlap = np.array([True, True, True, True, False, True, False, True, True, True, False], dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold=0.4,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            overlap_smaller_containment_attenuation=False,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    def test_containment_attenutation(self):
        full_instance_ids = np.array([0, 0, 0, 0, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0], dtype=np.int64)
        is_in_overlap = np.array([True, False, False, False], dtype=bool)

        point_indices = np.array([3, 4, 5, 6], dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold=0.5,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            overlap_smaller_containment_attenuation=True,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    def test_discard_buffer(self):
        full_instance_ids = np.array([-1, 0, 0, 1, 1, -1, 1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        is_in_overlap = np.array([False, True, True, True, True, True], dtype=bool)
        is_in_buffer = np.array([False, False, False, True, True, True], dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            is_in_buffer=is_in_buffer,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold=0.5,
            discard_buffer_threshold=0.75,
            allow_multiple_matches=True,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 1, 1, -1, 1], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    def test_min_points_per_instance(self):
        full_instance_ids = np.array([-1, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 1, 2, 2], dtype=np.int64)
        is_in_overlap = np.ones(len(tile_instance_ids), dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold=0.5,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            min_points_per_instance=2,
        )

        assert merged_instance_ids[0] == -1
        assert merged_instance_ids[1] == -1

    def test_combined_criterions(self):
        # existing instance 0 is matched based on IoU (1 in overlap area)
        # existing instance 1 is matched based on Overlap Smaller (1 in overlap area)
        full_instance_ids = np.array([-1, -1, 0, 1, 1, 0, 0, 0], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 1, -1], dtype=np.int64)
        is_in_overlap = np.array([False, False, True, True, True], dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="iou_overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold=0.3,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            min_points_per_instance=2,
            overlap_smaller_containment_attenuation=True,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 1, 1, 0, 0, 0], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    def test_missing_is_in_buffer(self):
        full_instance_ids = np.array([0, 0], dtype=np.int64)
        tile_instance_ids = np.array([0, 0], dtype=np.int64)

        is_in_overlap = np.array([True, True])

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        with pytest.raises(ValueError):
            overlap_based_tile_merging(
                full_instance_ids,
                tile_instance_ids,
                point_indices,
                is_in_overlap,
                discard_buffer_threshold=0.75,
            )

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
