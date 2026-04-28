"""Tests for pointtorch_dev.models.tile_mergers.OverlapBasedTileMerger."""

from typing import Any, Dict

import numpy as np
import torch
import pytest

from pointtorch_dev.models.tile_mergers import OverlapBasedTileMerger


class TestOverlapBasedTileMerger:
    """Tests for pointtorch_dev.models.tile_mergers.OverlapBasedTileMerger."""

    @pytest.mark.parametrize(
        "merger_arguments",
        [
            {"merging_criterion": "iou", "merging_threshold": 0.2, "compute_overlap_only_for_overlapping_area": True},
            {"merging_criterion": "iou", "merging_threshold": 0.2, "compute_overlap_only_for_overlapping_area": False},
            {
                "merging_criterion": "overlap_smaller",
                "merging_threshold": 0.4,
                "compute_overlap_only_for_overlapping_area": False,
            },
        ],
        ids=["iou_0.2", "overlap_smaller_0.4", "compute_overlap_only_for_overlapping_area_False"],
    )
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_instance_merging(self, merger_arguments: Dict[str, Any], device: str):
        tile_merger = OverlapBasedTileMerger(**merger_arguments)

        state_array_instance = np.array([0, 1, 0, 0, 1, -1, -1, 1, 2, -1])

        tile_dict = {
            "instance_segmentation": np.array([0, 0, 1, 1, 1]),
            "is_in_center": torch.tensor([True, False, False, True, True], device=device),
            "is_in_overlap": torch.tensor([False, True, True, False, False], device=device),
            "indices": torch.tensor([5, 2, 4, 6, 9], device=device),
        }

        if merger_arguments["compute_overlap_only_for_overlapping_area"]:
            expected_state_array_instance = np.array([0, 1, 0, 0, 1, 0, 1, 1, 2, 1])
        else:
            expected_state_array_instance = np.array([0, 1, 0, 0, 1, 0, 3, 1, 2, 3])

        tile_merger.merge_tiles("instance_segmentation", state_array_instance, tile_dict)
        np.testing.assert_array_equal(state_array_instance, expected_state_array_instance)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_semantic_merging(self, device: str):
        tile_merger = OverlapBasedTileMerger()

        state_array_semantic = np.array([1, 2, 1, 3, 2, 0, 0, 3, 3, 0], np.int64)

        tile_dict = {
            "semantic_segmentation": np.array([3, 3, 1, 2, 3]),
            "is_in_center": torch.tensor([True, False, False, True, True], device=device),
            "is_in_overlap": torch.tensor([False, True, True, False, False], device=device),
            "indices": torch.tensor([5, 2, 4, 6, 9], device=device),
        }

        expected_state_array_semantic = np.array([1, 2, 1, 3, 2, 3, 2, 3, 3, 3])

        tile_merger.merge_tiles("semantic_segmentation", state_array_semantic, tile_dict)

        np.testing.assert_array_equal(state_array_semantic, expected_state_array_semantic)

    @pytest.mark.parametrize("discard_buffer", [True, False])
    @pytest.mark.parametrize("drop_instances_in_overlap", [True, False])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_discard_buffer(self, discard_buffer: bool, drop_instances_in_overlap: bool, device: str):
        tile_merger = OverlapBasedTileMerger(
            discard_buffer=discard_buffer, drop_instances_in_overlap=drop_instances_in_overlap
        )

        state_array_instance = np.array([-1, -1, -1])

        tile_dict = {
            "instance_segmentation": np.array([0, 0, 1]),
            "is_in_center": torch.tensor([True, False, False], device=device),
            "is_in_overlap": torch.tensor([False, True, True], device=device),
            "is_in_buffer": torch.tensor([False, False, True], device=device),
            "indices": torch.tensor([0, 1, 2], device=device),
        }

        if discard_buffer or drop_instances_in_overlap:
            expected_state_array = np.array([0, 0, -1])
        else:
            expected_state_array = np.array([0, 0, 1])

        state_array_result = tile_merger.merge_tiles("instance_segmentation", state_array_instance, tile_dict)

        np.testing.assert_array_equal(state_array_result, expected_state_array)
