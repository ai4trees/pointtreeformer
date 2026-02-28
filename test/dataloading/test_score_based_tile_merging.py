"""Tests for pointtorch_dev.dataloading.score_based_tile_merging."""

from typing import Literal

import pytest

import numpy as np
import torch

from pointtorch_dev.dataloading import score_based_tile_merging


@pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
@pytest.mark.parametrize("invalid_instance_id", (-1, 0))
@pytest.mark.parametrize("matrix_nms_kernel", ("linear", "gaussian"))
class TestScoreBasedTileMerging:
    """Tests for pointtorch_dev.dataloading.score_based_tile_merging."""

    @pytest.mark.parametrize("resolve_overlaps", (True, False))
    def test_score_based_tile_merging(  # pylint: disable=too-many-locals
        self,
        invalid_instance_id: int,
        matrix_nms_kernel: Literal["linear", "gaussian"],
        resolve_overlaps: bool,
        device: str,
    ):
        start_instance_id = invalid_instance_id + 1
        full_instance_ids = (
            np.array([0, 0, -1, -1, -1, 1, 1, 1, -1, -1, 2, 2, 2, 2, -1, -1, -1], dtype=np.int64) + start_instance_id
        )
        tile_instance_ids = np.array([1, 1, 0, 0, 2, 2, 2, 3, 3, 3, 3], dtype=np.int64) + start_instance_id
        point_indices = np.array([1, 2, 4, 9, 6, 7, 8, 13, 14, 15, 16], dtype=np.int64)
        is_in_buffer = np.array(
            [False, True, False, False, False, False, False, False, False, False, False], dtype=bool
        )

        existing_instance_scores = {0: 0.5, 1: 0.9, 2: 0.8}
        tile_instance_scores = {0: 0.6, 1: 0.7, 2: 0.65, 3: 0.7}

        existing_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in existing_instance_scores.items()
        }
        tile_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in tile_instance_scores.items()
        }

        min_instance_score = 0.4

        expected_merged_instance_ids = (
            np.array([0, 0, -1, -1, 2, 1, 1, 1, -1, 2, 3, 3, 3, 3, 4, 4, 4], dtype=np.int64) + start_instance_id
        )

        expected_merged_scores = {0: 0.5, 1: 0.9, 2: 0.6, 3: 0.8, 4: 0.7}
        expected_merged_scores = {
            instance_id + start_instance_id: score for instance_id, score in expected_merged_scores.items()
        }

        merged_instance_ids, merged_scores = score_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            existing_instance_scores,
            tile_instance_scores,
            min_instance_score,
            invalid_instance_id=invalid_instance_id,
            matrix_nms_kernel=matrix_nms_kernel,
            device=device,
            resolve_overlaps=resolve_overlaps,
        )

        assert len(np.unique(expected_merged_instance_ids)) == len(np.unique(merged_instance_ids))
        assert len(expected_merged_scores) == len(merged_scores)

        for instance_id in expected_merged_scores:
            instance_mask = expected_merged_instance_ids == instance_id
            corresponding_instance_id = merged_instance_ids[instance_mask][0]
            check_mask = np.ones(len(instance_mask), dtype=bool)

            # if resolve_overlaps is False, it is not determined how the overlap between instance 3 and 4 is resolved
            if not resolve_overlaps and instance_id in np.array([3, 4]) + start_instance_id:
                check_mask[-4] = False

            np.testing.assert_array_equal(
                instance_mask[check_mask], (merged_instance_ids == corresponding_instance_id)[check_mask]
            )

            assert expected_merged_scores[instance_id] == merged_scores[corresponding_instance_id]

    @pytest.mark.parametrize("resolve_overlaps", (True, False))
    def test_no_indices_already_assigned(  # pylint: disable=too-many-locals
        self,
        invalid_instance_id: int,
        matrix_nms_kernel: Literal["linear", "gaussian"],
        resolve_overlaps: bool,
        device: str,
    ):
        start_instance_id = invalid_instance_id + 1

        full_instance_ids = np.array([-1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int64) + start_instance_id
        tile_instance_ids = np.array([1, 0, 0, 2, 2, 3], dtype=np.int64) + start_instance_id
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_buffer = np.array([False, False, True, False, False, False], dtype=bool)

        existing_instance_scores = {}
        tile_instance_scores = {0: 0.9, 1: 0.8, 2: 0.9, 3: 0.2}
        tile_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in tile_instance_scores.items()
        }

        min_instance_score = 0.4

        merged_instance_ids, merged_scores = score_based_tile_merging(
            full_instance_ids,
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            existing_instance_scores,
            tile_instance_scores,
            min_instance_score,
            invalid_instance_id=invalid_instance_id,
            matrix_nms_kernel=matrix_nms_kernel,
            device=device,
            resolve_overlaps=resolve_overlaps,
        )

        expected_merged_instance_ids = np.array([0, -1, -1, 1, 1, -1, -1, -1], dtype=np.int64) + start_instance_id
        expected_merged_scores = {0: 0.8, 1: 0.9}
        expected_merged_scores = {
            instance_id + start_instance_id: score for instance_id, score in expected_merged_scores.items()
        }

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

        assert expected_merged_scores == merged_scores

    @pytest.mark.parametrize("resolve_overlaps", (True, False))
    def test_no_new_instances_in_tile(
        self,
        invalid_instance_id: int,
        matrix_nms_kernel: Literal["linear", "gaussian"],
        resolve_overlaps: bool,
        device: str,
    ):
        start_instance_id = invalid_instance_id + 1

        full_instance_ids = np.array([-1, 0, 0, 1, 1, 1, -1], dtype=np.int64) + start_instance_id
        tile_instance_ids = np.array([-1, -1], dtype=np.int64) + start_instance_id
        point_indices = np.array([0, len(full_instance_ids) - 1], dtype=np.int64)
        is_in_buffer = np.array([False, True], dtype=bool)

        existing_instance_scores = {0: 0.9, 1: 0.8}
        existing_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in existing_instance_scores.items()
        }
        tile_instance_scores = {}

        min_instance_score = 0.4

        merged_instance_ids, merged_scores = score_based_tile_merging(
            full_instance_ids.copy(),
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            existing_instance_scores.copy(),
            tile_instance_scores,
            min_instance_score,
            invalid_instance_id=invalid_instance_id,
            matrix_nms_kernel=matrix_nms_kernel,
            device=device,
            resolve_overlaps=resolve_overlaps,
        )

        np.testing.assert_array_equal(full_instance_ids, merged_instance_ids)

        assert existing_instance_scores == merged_scores

    @pytest.mark.parametrize("resolve_overlaps", (True, False))
    def test_discard_new_instances(
        self,
        invalid_instance_id: int,
        matrix_nms_kernel: Literal["linear", "gaussian"],
        resolve_overlaps: bool,
        device: str,
    ):
        start_instance_id = invalid_instance_id + 1

        full_instance_ids = np.array([-1, 0, 1, 1, 1, 1, -1], dtype=np.int64) + start_instance_id
        tile_instance_ids = np.array([-1, 0, 1, 1], dtype=np.int64) + start_instance_id
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_buffer = np.zeros(len(tile_instance_ids), dtype=bool)

        existing_instance_scores = {0: 0.9, 1: 0.8}
        existing_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in existing_instance_scores.items()
        }
        # new instances should be discarded since they have lower scores than the existing ones
        tile_instance_scores = {0: 0.6, 1: 0.5}
        tile_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in tile_instance_scores.items()
        }

        min_instance_score = 0.4

        merged_instance_ids, merged_scores = score_based_tile_merging(
            full_instance_ids.copy(),
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            existing_instance_scores.copy(),
            tile_instance_scores,
            min_instance_score,
            invalid_instance_id=invalid_instance_id,
            matrix_nms_kernel=matrix_nms_kernel,
            device=device,
            resolve_overlaps=resolve_overlaps,
        )

        np.testing.assert_array_equal(full_instance_ids, merged_instance_ids)

        assert existing_instance_scores == merged_scores

    @pytest.mark.parametrize("resolve_overlaps", (True, False))
    def test_replace_existing_instances(  # pylint: disable=too-many-locals
        self,
        invalid_instance_id: int,
        matrix_nms_kernel: Literal["linear", "gaussian"],
        resolve_overlaps: bool,
        device: str,
    ):
        start_instance_id = invalid_instance_id + 1

        full_instance_ids = np.array([-1, 0, 1, 1, 1, 1, -1], dtype=np.int64) + start_instance_id
        tile_instance_ids = np.array([-1, 0, 1, 1], dtype=np.int64) + start_instance_id
        point_indices = np.arange(len(tile_instance_ids), dtype=np.int64)
        is_in_buffer = np.zeros(len(tile_instance_ids), dtype=bool)

        existing_instance_scores = {0: 0.6, 1: 0.5}
        existing_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in existing_instance_scores.items()
        }
        # new instances should be replace existing ones since they have higher scores
        tile_instance_scores = {0: 0.9, 1: 0.8}
        tile_instance_scores = {
            instance_id + start_instance_id: score for instance_id, score in tile_instance_scores.items()
        }

        min_instance_score = 0.4

        merged_instance_ids, merged_scores = score_based_tile_merging(
            full_instance_ids.copy(),
            tile_instance_ids,
            point_indices,
            is_in_buffer,
            existing_instance_scores.copy(),
            tile_instance_scores,
            min_instance_score,
            invalid_instance_id=invalid_instance_id,
            matrix_nms_kernel=matrix_nms_kernel,
            device=device,
            resolve_overlaps=resolve_overlaps,
        )

        expected_merged_instance_ids = np.array([-1, 0, 1, 1, -1, -1, -1], dtype=np.int64) + start_instance_id

        np.testing.assert_array_equal(expected_merged_instance_ids, merged_instance_ids)

        assert tile_instance_scores == merged_scores
