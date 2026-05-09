"""Tests for pointtorch_dev.models.tile_mergers.ForAiNetOverlapBasedTileMerger."""

import numpy as np
import torch

from pointtorch_dev.models.tile_mergers import ForAiNetOverlapBasedTileMerger


class TestForAiNetOverlapBasedTileMerger:
    """Tests for pointtorch_dev.models.tile_mergers.ForAiNetOverlapBasedTileMerger."""

    def test_instance_merging(self):
        tile_merger = ForAiNetOverlapBasedTileMerger(merging_threshold=0.4)

        state_array_instance = np.array([0, 0, 0, -1, -1, -1, -1], dtype=np.int64)
        tile_dict = {
            "instance_segmentation": np.array([1, 2, 2, 2, 1, 1], dtype=np.int64),
            "indices": np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
        }

        merged_state_array = tile_merger.merge_tiles("instance_segmentation", state_array_instance, tile_dict)

        expected_state_array = np.array([0, 0, 0, 0, 1, 1, -1], dtype=np.int64)
        np.testing.assert_array_equal(merged_state_array, expected_state_array)
        np.testing.assert_array_equal(state_array_instance, merged_state_array)

    def test_non_instance_merging(self):
        tile_merger = ForAiNetOverlapBasedTileMerger()

        state_array_semantic = np.array([-1, 2, 1, 3, -1, -1], dtype=np.int64)
        tile_dict = {
            "semantic_segmentation": np.array([3, 3, 1, 2], dtype=np.int64),
            "is_in_center": torch.tensor([True, False, True, True]),
            "indices": torch.tensor([0, 1, 4, 5]),
        }

        merged_state_array = tile_merger.merge_tiles("semantic_segmentation", state_array_semantic, tile_dict)

        expected_merged_state_array = np.array([3, 2, 1, 3, 1, 2], dtype=np.int64)

        np.testing.assert_array_equal(merged_state_array, expected_merged_state_array)
