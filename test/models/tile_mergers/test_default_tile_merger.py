"""Tests for pointtorch_dev.models.tile_mergers.DefaultTileMerger."""

from typing import Dict

import numpy as np
import numpy.typing as npt
import pytest
import torch

from pointtorch_dev.models.tile_mergers import DefaultTileMerger


class TestDefaultTileMerger:
    """Tests for pointtorch_dev.models.tile_mergers.DefaultTileMerger."""

    @pytest.mark.parametrize("use_torch", (True, False))
    @pytest.mark.parametrize("use_buffer", (True, False))
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_merge_tiles(self, use_torch: bool, use_buffer: bool, device: str):

        state_array_segmentation = np.array([1, 2, 1, 3, 2, 0, 0, 3, 3, 0], np.int64)
        state_array_key = "segmentation"

        tile_dict = {
            state_array_key: np.array([3, 3, 1, 2, 3], dtype=np.int64),
            "indices": torch.tensor([5, 2, 4, 6, 9]),
        }

        if use_buffer:
            tile_dict["is_in_buffer"] = torch.tensor([False, True, True, False, False], device=device)
        else:
            tile_dict["is_in_center"] = torch.tensor([True, False, False, True, True], device=device)

        if use_torch:
            tile_dict[state_array_key] = torch.from_numpy(tile_dict[state_array_key]).to(device)

        tile_merger = DefaultTileMerger()

        state_array_segmentation_result = tile_merger(state_array_key, state_array_segmentation, tile_dict)

        np.testing.assert_array_equal(state_array_segmentation, state_array_segmentation_result)

        expected_state_array = np.array([1, 2, 1, 3, 2, 3, 2, 3, 3, 3], dtype=np.int64)
        np.testing.assert_array_equal(state_array_segmentation_result, expected_state_array)

    def test_validation(self):
        class TestTileMerger(DefaultTileMerger):
            """
            Testing tile merger with dummies as additional state arrays/dicts.
            """

            @staticmethod
            def additional_state_arrays():
                return ["dummy"]

            @staticmethod
            def additional_state_dicts():
                return ["dummy"]

        tile_merger = TestTileMerger()

        state_array_segmentation = np.empty(10)
        state_array_key = "segmentation"
        tile_dict = {
            state_array_key: torch.rand(5),
            "is_in_center": torch.randint(0, 2, (5,), dtype=torch.bool),
            "indices": torch.randperm(10)[:5],
        }

        empty_extra_state_arrays: Dict[str, npt.NDArray] = {}
        empty_extra_state_dicts = {}

        extra_state_arrays = {"dummy": np.empty(10)}
        extra_state_dicts = {"dummy": np.empty(10)}

        with pytest.raises(ValueError):
            tile_merger.merge_tiles(
                "segmentation",
                state_array_segmentation,
                tile_dict,
                extra_state_arrays=None,
                extra_state_dicts=extra_state_dicts,
            )
        with pytest.raises(KeyError):
            tile_merger.merge_tiles(
                "segmentation",
                state_array_segmentation,
                tile_dict,
                extra_state_arrays=empty_extra_state_arrays,
                extra_state_dicts=extra_state_dicts,
            )
        with pytest.raises(ValueError):
            tile_merger.merge_tiles(
                "segmentation",
                state_array_segmentation,
                tile_dict,
                extra_state_arrays=extra_state_arrays,
                extra_state_dicts=None,
            )
        with pytest.raises(KeyError):
            tile_merger.merge_tiles(
                "segmentation",
                state_array_segmentation,
                tile_dict,
                extra_state_arrays=extra_state_arrays,
                extra_state_dicts=empty_extra_state_dicts,
            )

        tile_merger.merge_tiles(
            "segmentation",
            state_array_segmentation,
            tile_dict,
            extra_state_arrays=extra_state_arrays,
            extra_state_dicts=extra_state_dicts,
        )
