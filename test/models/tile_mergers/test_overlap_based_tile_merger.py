"""Tests for pointtorch_dev.models.tile_mergers.OverlapBasedTileMerger."""

from typing import Any, Dict, Optional

import numpy as np
import torch
import pytest

from pointtorch_dev.models.tile_mergers import OverlapBasedTileMerger


class TestOverlapBasedTileMerger:
    """Tests for pointtorch_dev.models.tile_mergers.OverlapBasedTileMerger."""

    @pytest.mark.parametrize(
        "merger_arguments",
        [
            {
                "merging_criterion": "iou",
                "merging_threshold_iou": 0.2,
                "compute_overlap_only_for_overlapping_area": True,
            },
            {
                "merging_criterion": "iou",
                "merging_threshold_iou": 0.4,
                "compute_overlap_only_for_overlapping_area": False,
            },
            {
                "merging_criterion": "overlap_smaller",
                "merging_threshold_overlap_smaller": 0.4,
                "compute_overlap_only_for_overlapping_area": False,
            },
        ],
        ids=["iou_0.2_overlap_only", "iou_0.4", "overlap_smaller_0.4_overlap_only"],
    )
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_instance_merging(self, merger_arguments: Dict[str, Any], device: str):
        tile_merger = OverlapBasedTileMerger(
            **merger_arguments, instance_write_resolution="preserve_existing", discard_buffer_threshold=None
        )

        state_array_instance = np.array([0, 1, 0, 0, 1, -2, -2, 1, 2, -2, 1])

        tile_dict = {
            "instance_segmentation": np.array([0, 0, 1, 1, 1]),
            "is_in_center": torch.tensor([True, False, False, True, True], device=device),
            "is_in_overlap": torch.tensor([False, True, True, False, False], device=device),
            "indices": torch.tensor([5, 2, 4, 6, 9], device=device),
            "dataset_id": "point_cloud_1",
        }

        if merger_arguments["compute_overlap_only_for_overlapping_area"]:
            expected_state_array_instance = np.array([0, 1, 0, 0, 1, 0, 1, 1, 2, 1, 1])
        else:
            expected_state_array_instance = np.array([0, 1, 0, 0, 1, 0, 3, 1, 2, 3, 1])

        tile_merger.merge_tiles(
            "instance_segmentation",
            state_array_instance,
            tile_dict,
            extra_state_dicts={"instance_merge_state": {}},
        )
        np.testing.assert_array_equal(state_array_instance, expected_state_array_instance)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_semantic_merging(self, device: str):
        tile_merger = OverlapBasedTileMerger(instance_write_resolution="preserve_existing")

        state_array_semantic = np.array([1, 2, 1, 3, 2, 0, 0, 3, 3, 0], np.int64)

        tile_dict = {
            "semantic_segmentation": np.array([3, 3, 1, 2, 3]),
            "is_in_center": torch.tensor([True, False, False, True, True], device=device),
            "is_in_overlap": torch.tensor([False, True, True, False, False], device=device),
            "indices": torch.tensor([5, 2, 4, 6, 9], device=device),
        }

        expected_state_array_semantic = np.array([1, 2, 1, 3, 2, 3, 2, 3, 3, 3])

        tile_merger.merge_tiles(
            "semantic_segmentation",
            state_array_semantic,
            tile_dict,
            extra_state_dicts={"instance_merge_state": {}},
        )

        np.testing.assert_array_equal(state_array_semantic, expected_state_array_semantic)

    @pytest.mark.parametrize("discard_buffer_threshold", [0.75, None])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_discard_buffer(self, discard_buffer_threshold: Optional[float], device: str):
        tile_merger = OverlapBasedTileMerger(
            discard_buffer_threshold=discard_buffer_threshold, instance_write_resolution="preserve_existing"
        )

        state_array_instance = np.array([-2, -2, -2])

        tile_dict = {
            "instance_segmentation": np.array([0, 0, 1]),
            "is_in_center": torch.tensor([True, False, False], device=device),
            "is_in_overlap": torch.tensor([False, True, True], device=device),
            "is_in_buffer": torch.tensor([False, False, True], device=device),
            "indices": torch.tensor([0, 1, 2], device=device),
            "dataset_id": "point_cloud_1",
        }

        if discard_buffer_threshold is not None:
            expected_state_array = np.array([0, 0, -1])
        else:
            expected_state_array = np.array([0, 0, 1])

        state_array_result = tile_merger.merge_tiles(
            "instance_segmentation",
            state_array_instance,
            tile_dict,
            extra_state_dicts={"instance_merge_state": {}},
        )

        np.testing.assert_array_equal(state_array_result, expected_state_array)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_instance_merge_state_reset(self, device: str):
        tile_merger = OverlapBasedTileMerger(
            instance_write_resolution="preserve_existing", discard_buffer_threshold=None, min_points_per_instance=3
        )

        # first pass over the point cloud that is interrupted before its last tile (e.g., in a sanity check)
        tile_dict_first_pass = {
            "instance_segmentation": np.array([0, 0, 0, 0]),
            "is_in_center": torch.tensor([True, True, True, True], device=device),
            "is_in_overlap": torch.tensor([False, False, False, False], device=device),
            "indices": torch.tensor([0, 1, 2, 3], device=device),
        }
        tile_merger.merge_tiles(
            "instance_segmentation",
            np.full(4, fill_value=-1, dtype=np.int64),
            tile_dict_first_pass,
            extra_state_dicts={"instance_merge_state": {}},
        )

        # second pass with reset state: the instance has fewer than min_points_per_instance points and must be
        # discarded, which requires that no index from the first pass is reused
        tile_dict_second_pass = {
            "instance_segmentation": np.array([0, 0]),
            "is_in_center": torch.tensor([True, True], device=device),
            "is_in_overlap": torch.tensor([False, False], device=device),
            "indices": torch.tensor([0, 1], device=device),
        }
        state_array_result = tile_merger.merge_tiles(
            "instance_segmentation",
            np.full(4, fill_value=-1, dtype=np.int64),
            tile_dict_second_pass,
            extra_state_dicts={"instance_merge_state": {}},
        )

        np.testing.assert_array_equal(state_array_result, np.array([-1, -1, -1, -1]))

    def test_missing_instance_merge_state(self):
        tile_merger = OverlapBasedTileMerger(instance_write_resolution="preserve_existing")

        tile_dict = {
            "instance_segmentation": np.array([0, 0]),
            "is_in_center": torch.tensor([True, True]),
            "is_in_overlap": torch.tensor([False, False]),
            "indices": torch.tensor([0, 1]),
        }

        with pytest.raises(ValueError):
            tile_merger.merge_tiles("instance_segmentation", np.full(2, fill_value=-1, dtype=np.int64), tile_dict)
