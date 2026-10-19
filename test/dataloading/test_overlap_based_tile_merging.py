"""Tests for pointtorch_dev.dataloading.overlap_based_tile_merging."""

from typing import Any, Dict, Literal, Optional

import pytest

import numpy as np

from pointtorch_dev.dataloading import overlap_based_tile_merging


class TestOverlapBasedTileMerging:
    """Tests for pointtorch_dev.dataloading.overlap_based_tile_merging."""

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_overlap_based_tile_merging(
        self,
        use_instance_merge_state: bool,
        compute_overlap_only_for_overlapping_area: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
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
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            merging_threshold_iou=0.9 if compute_overlap_only_for_overlapping_area else 0.3,
            merging_threshold_overlap_smaller=0.9 if compute_overlap_only_for_overlapping_area else 0.3,
            discard_buffer_threshold=None,
            allow_multiple_matches=False,
            instance_write_resolution="preserve_existing",
        )

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("allow_multiple_matches", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_no_indices_already_assigned(
        self,
        use_instance_merge_state: bool,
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
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            discard_buffer_threshold=None,
            allow_multiple_matches=allow_multiple_matches,
            instance_write_resolution="preserve_existing",
        )

        expected_merged_instance_ids = np.array([1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", [True, False])
    @pytest.mark.parametrize("allow_multiple_matches", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_all_indices_already_assigned(
        self,
        use_instance_merge_state: bool,
        compute_overlap_only_for_overlapping_area: bool,
        allow_multiple_matches: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 1, 1, 1, 1, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([1, 1, 1, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_overlap = np.array([True, True, True, True, True], dtype=bool)

        expected_merged_instance_ids = full_instance_ids.copy()

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            discard_buffer_threshold=None,
            allow_multiple_matches=allow_multiple_matches,
            instance_write_resolution="preserve_existing",
        )

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_completely_in_overlap(
        self,
        use_instance_merge_state: bool,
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
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            discard_buffer_threshold=None,
            allow_multiple_matches=False,
            merging_threshold_iou=0.4,
            merging_threshold_overlap_smaller=0.4,
            instance_write_resolution="preserve_existing",
        )

        expected_merged_instance_ids = np.array([1, 1, 0, 0, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_write_resolution_preserve_existing(
        self,
        use_instance_merge_state: bool,
        compute_overlap_only_for_overlapping_area: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
    ):
        full_instance_ids = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_overlap = np.ones(len(tile_instance_ids), dtype=bool)

        expected_merged_instance_ids = full_instance_ids.copy()

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="preserve_existing",
            discard_buffer_threshold=None,
            allow_multiple_matches=False,
        )

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("allow_multiple_matches", (True, False))
    @pytest.mark.parametrize("use_soft_overlap", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    def test_instance_write_resolution_probability(
        self,
        use_instance_merge_state: bool,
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
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="probability",
            full_instance_probabilities=full_instance_probabilities,
            tile_instance_probabilities=tile_instance_probabilities,
            use_soft_overlap=use_soft_overlap,
            allow_multiple_matches=allow_multiple_matches,
            discard_buffer_threshold=None,
            merging_threshold_iou=0.4,
            merging_threshold_overlap_smaller=0.4,
            multiple_matches_max_containment=1.0,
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

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    def test_instance_write_resolution_preserve_existing_updates_probabilities(self, use_instance_merge_state: bool):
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
            instance_merge_state={} if use_instance_merge_state else None,
            instance_write_resolution="preserve_existing",
            full_instance_probabilities=full_instance_probabilities,
            tile_instance_probabilities=tile_instance_probabilities,
            use_soft_overlap=True,
            discard_buffer_threshold=None,
        )

        np.testing.assert_array_equal(merged_instance_ids, np.array([-1, 0, 0, -1], dtype=np.int64))
        np.testing.assert_array_equal(full_instance_probabilities, np.array([0.0, 0.8, 0.6, 0.0], dtype=np.float64))

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("instance_write_resolution", ["preserve_existing", "probability"])
    def test_min_points_per_instance_resets_probabilities(
        self, use_instance_merge_state: bool, instance_write_resolution: Literal["preserve_existing", "probability"]
    ):
        full_instance_ids = np.array([-1, -1, -1, -1], dtype=np.int64)
        full_instance_probabilities = np.zeros(4, dtype=np.float64)
        instance_merge_state: Optional[Dict[str, Any]] = {} if use_instance_merge_state else None

        merging_kwargs: Dict[str, Any] = {
            "instance_merge_state": instance_merge_state,
            "instance_write_resolution": instance_write_resolution,
            "full_instance_probabilities": full_instance_probabilities,
            "min_points_per_instance": 2,
            "discard_buffer_threshold": None,
        }

        # first tile: instance 1 has fewer than min_points_per_instance points and is discarded
        overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids=np.array([0, 0, 1], dtype=np.int64),
            point_indices=np.array([0, 1, 2], dtype=np.int64),
            is_in_overlap=np.array([False, False, False], dtype=bool),
            tile_instance_probabilities=np.array([0.9, 0.9, 0.8], dtype=np.float64),
            **merging_kwargs,
        )

        np.testing.assert_array_equal(full_instance_ids, np.array([0, 0, -1, -1], dtype=np.int64))
        np.testing.assert_array_equal(full_instance_probabilities, np.array([0.9, 0.9, 0.0, 0.0], dtype=np.float64))

        # second tile: a new instance with lower probabilities must be able to claim the point of the discarded
        # instance
        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids=np.array([0, 0], dtype=np.int64),
            point_indices=np.array([2, 3], dtype=np.int64),
            is_in_overlap=np.array([True, False], dtype=bool),
            tile_instance_probabilities=np.array([0.5, 0.5], dtype=np.float64),
            **merging_kwargs,
        )

        np.testing.assert_array_equal(merged_instance_ids, np.array([0, 0, 1, 1], dtype=np.int64))
        np.testing.assert_array_equal(full_instance_probabilities, np.array([0.9, 0.9, 0.5, 0.5], dtype=np.float64))
        if instance_merge_state is not None:
            # the weighted size of each instance must equal the sum of its stored per-point probabilities
            assert instance_merge_state["weighted_sizes"][0] == pytest.approx(1.8)
            assert instance_merge_state["weighted_sizes"][1] == pytest.approx(1.0)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("use_soft_overlap", (True, False))
    @pytest.mark.parametrize("merging_criterion", ["iou", "overlap_smaller"])
    @pytest.mark.parametrize("discard_fragment_threshold", [0.95, 0.5, None])
    def test_soft_overlaps(
        self,
        use_instance_merge_state: bool,
        compute_overlap_only_for_overlapping_area: bool,
        use_soft_overlap: bool,
        merging_criterion: Literal["iou", "overlap_smaller"],
        discard_fragment_threshold: float,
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
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="probability",
            full_instance_probabilities=full_instance_probabilities,
            tile_instance_probabilities=tile_instance_probabilities,
            use_soft_overlap=use_soft_overlap,
            merging_threshold_iou=0.5,
            merging_threshold_overlap_smaller=0.5,
            discard_buffer_threshold=None,
            discard_fragment_threshold=discard_fragment_threshold,
            allow_multiple_matches=False,
        )

        if use_soft_overlap and merging_criterion == "iou":
            # when including points outside the overlap area, the soft score between existing instance 0 and
            # new instance 0 becomes lower than 0.5, so they are not merged in that case
            if discard_fragment_threshold is None or discard_fragment_threshold >= 6 / 7:
                expected_merged_instance_ids = np.array([3, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
            else:
                expected_merged_instance_ids = np.array([-1, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("merging_criterion", ["overlap_smaller", "iou_overlap_smaller"])
    def test_allow_multiple_matches(
        self,
        use_instance_merge_state: bool,
        merging_criterion: Literal["overlap_smaller", "iou", "iou_overlap_smaller"],
    ):
        # instance 0 in tile should merge instance 0 and 1
        # instance 2 in tile should merge with instance 1, which was merged into 0 previously
        # instance 3 in tile should merge with instance 1 and 2
        full_instance_ids = np.array([0, 0, 1, 1, -1, 1, -1, 1, 1, 2, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0, 0, 2, 2, 3, 3, 3, 3, 3], dtype=np.int64)
        is_in_overlap = np.array(
            [True, True, True, True, False, True, False, True, True, True, False, True], dtype=bool
        )

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion=merging_criterion,
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.3,
            merging_threshold_overlap_smaller=0.3,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            overlap_smaller_containment_attenuation=False,
            multiple_matches_max_containment=1.0,
            overlap_smaller_containment_threshold=0.1,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("multiple_matches_max_containment", (0.1, 0.8))
    @pytest.mark.parametrize("compute_overlap_only_for_overlapping_area", (True, False))
    @pytest.mark.parametrize("merging_criterion", ("overlap_smaller", "iou"))
    def test_multiple_matches_max_containment(
        self,
        use_instance_merge_state: bool,
        multiple_matches_max_containment: float,
        compute_overlap_only_for_overlapping_area: bool,
        merging_criterion: Literal["overlap_smaller", "iou"],
    ):
        full_instance_ids = np.array([0, 1, 1, -1, 0, 1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0], dtype=np.int64)
        is_in_overlap = np.array([True, True, True, False], dtype=bool)
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids.copy(),
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=compute_overlap_only_for_overlapping_area,
            merging_criterion=merging_criterion,
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.2,
            merging_threshold_overlap_smaller=0.2,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            multiple_matches_max_containment=multiple_matches_max_containment,
            overlap_smaller_containment_attenuation=False,
        )

        if multiple_matches_max_containment >= 0.75:
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        else:
            if merging_criterion == "overlap_smaller":
                expected_merged_instance_ids = np.array([0, 1, 1, 0, 0, 1], dtype=np.int64)
            else:
                expected_merged_instance_ids = np.array([0, 1, 1, 1, 0, 1], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    def test_allow_multiple_only_with_smaller_instances(self, use_instance_merge_state: bool):
        full_instance_ids = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0], dtype=np.int64)
        is_in_overlap = np.array([True, True], dtype=bool)

        point_indices = np.array([1, 2], dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.4,
            merging_threshold_overlap_smaller=0.4,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            overlap_smaller_containment_attenuation=False,
            multiple_matches_max_containment=1.0,
        )

        expected_merged_instance_ids = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    def test_containment_attenutation(self, use_instance_merge_state: bool):
        full_instance_ids = np.array([0, 0, 0, 0, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0, 0], dtype=np.int64)
        is_in_overlap = np.array([True, False, False, False], dtype=bool)

        point_indices = np.array([3, 4, 5, 6], dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.5,
            merging_threshold_overlap_smaller=0.5,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            overlap_smaller_containment_attenuation=True,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("overlap_smaller_containment_threshold", (0.5, 0.01))
    def test_overlap_smaller_containment_threshold(
        self, use_instance_merge_state: bool, overlap_smaller_containment_threshold: float
    ):
        full_instance_ids = np.array([0, -1, -1, 0, 0, 0, 0], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0], dtype=np.int64)
        is_in_overlap = np.array([True, False, False], dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.5,
            merging_threshold_overlap_smaller=0.5,
            discard_buffer_threshold=None,
            overlap_smaller_containment_threshold=overlap_smaller_containment_threshold,
        )

        if overlap_smaller_containment_threshold >= 1 / 3:
            expected_merged_instance_ids = np.array([0, 1, 1, 0, 0, 0, 0], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    @pytest.mark.parametrize("overlap_smaller_use_global_size", (True, False))
    def test_overlap_smaller_use_global_size(
        self, use_instance_merge_state: bool, overlap_smaller_use_global_size: bool
    ):
        full_instance_ids = np.array([0, -1, -1, 0, 0, 0, 0], dtype=np.int64)
        tile_instance_ids = np.array([0, 0, 0], dtype=np.int64)
        is_in_overlap = np.array([True, True, True], dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.5,
            merging_threshold_overlap_smaller=0.5,
            discard_buffer_threshold=None,
            overlap_smaller_use_global_size=overlap_smaller_use_global_size,
            overlap_smaller_containment_threshold=None,
        )

        if overlap_smaller_use_global_size:
            expected_merged_instance_ids = np.array([0, 1, 1, 0, 0, 0, 0], dtype=np.int64)
        else:
            expected_merged_instance_ids = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    def test_discard_buffer(self, use_instance_merge_state: bool):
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
            instance_merge_state={} if use_instance_merge_state else None,
            is_in_buffer=is_in_buffer,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.5,
            merging_threshold_overlap_smaller=0.5,
            discard_buffer_threshold=0.75,
            allow_multiple_matches=True,
        )

        expected_merged_instance_ids = np.array([0, 0, 0, 1, 1, -1, 1], dtype=np.int64)

        np.testing.assert_array_equal(merged_instance_ids, expected_merged_instance_ids)

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    def test_min_points_per_instance(self, use_instance_merge_state: bool):
        full_instance_ids = np.array([-1, -1, -1, -1], dtype=np.int64)
        tile_instance_ids = np.array([0, 1, 2, 2], dtype=np.int64)
        is_in_overlap = np.ones(len(tile_instance_ids), dtype=bool)

        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)

        merged_instance_ids = overlap_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_overlap,
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.5,
            merging_threshold_overlap_smaller=0.5,
            discard_buffer_threshold=None,
            allow_multiple_matches=True,
            min_points_per_instance=2,
        )

        assert merged_instance_ids[0] == -1
        assert merged_instance_ids[1] == -1

    @pytest.mark.parametrize("use_instance_merge_state", [True, False])
    def test_combined_criterions(self, use_instance_merge_state: bool):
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
            instance_merge_state={} if use_instance_merge_state else None,
            compute_overlap_only_for_overlapping_area=True,
            merging_criterion="iou_overlap_smaller",
            instance_write_resolution="preserve_existing",
            use_soft_overlap=False,
            merging_threshold_iou=0.3,
            merging_threshold_overlap_smaller=0.3,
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
