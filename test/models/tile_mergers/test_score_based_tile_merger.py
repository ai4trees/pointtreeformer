"""Tests for pointtorch_dev.models.tile_mergers.ScoreBasedTileMerger."""

import numpy as np
import torch
import pytest

from pointtorch_dev.models.tile_mergers import ScoreBasedTileMerger


class TestScoreBasedTileMerger:
    """Tests for pointtorch_dev.models.tile_mergers.ScoreBasedTileMerger."""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_instance_merging(self, device: str):
        tile_merger = ScoreBasedTileMerger()

        state_array_instance = np.array([0, 1, 0, 0, 1, -1, -1, 1, 2, -1])

        tile_dict = {
            "instance_segmentation": np.array([0, 1, 1, 0, 0, 2]),
            "is_in_center": torch.tensor([True, False, True, True, True, True], device=device),
            "is_in_buffer": torch.tensor([False, True, False, False, False, True], device=device),
            "indices": torch.tensor([5, 3, 4, 2, 9, 6], device=device),
            "instance_scores": {0: 0.95, 1: 0.9, 2: 0.2},
        }

        extra_state_dicts = {
            "instance_scores": {
                0: 0.9,
                1: 0.9,
                2: 0.9,
            }
        }

        expected_state_array_instance = np.array([0, 1, 3, 0, 1, 3, -1, 1, 2, 3])

        state_array_instance = tile_merger.merge_tiles(
            "instance_segmentation", state_array_instance, tile_dict, extra_state_dicts=extra_state_dicts
        )
        np.testing.assert_array_equal(state_array_instance, expected_state_array_instance)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_semantic_merging(self, device: str):
        tile_merger = ScoreBasedTileMerger()

        state_array_semantic = np.array([1, 2, 1, 3, 2, 0, 0, 3, 3, 0], np.int64)

        tile_dict = {
            "semantic_segmentation": np.array([3, 3, 1, 2, 3]),
            "is_in_center": torch.tensor([True, False, False, True, True], device=device),
            "is_in_buffer": torch.tensor([False, True, True, False, False], device=device),
            "indices": torch.tensor([5, 2, 4, 6, 9], device=device),
        }

        extra_state_dicts = {
            "instance_scores": {
                0: 0.9,
                1: 0.9,
                2: 0.9,
            }
        }

        expected_state_array_semantic = np.array([1, 2, 1, 3, 2, 3, 2, 3, 3, 3])

        tile_merger.merge_tiles(
            "semantic_segmentation", state_array_semantic, tile_dict, extra_state_dicts=extra_state_dicts
        )

        np.testing.assert_array_equal(state_array_semantic, expected_state_array_semantic)
