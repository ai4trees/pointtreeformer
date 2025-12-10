"""Tests for pointtorch_dev.models.blocks.oneformer_3d.matchers.One2ManyMatcher."""

import pytest
import torch

from pointtorch_dev.models.blocks.one_former_3d.matchers import One2ManyMatcher


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
class TestOne2ManyMatcher:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.matchers.One2ManyMatcher."""

    def test_matcher(self, device: str):
        matcher = One2ManyMatcher()

        matching_masks = torch.tensor(
            [
                [False, True, False, False, False],
                [True, False, True, False, False],
                [False, False, False, False, False],
                [False, False, False, True, False],
            ],
            dtype=torch.bool,
            device=device,
        )

        query_indices, target_indices = matcher(matching_masks)

        sorting_indices = torch.argsort(query_indices)
        query_indices = query_indices[sorting_indices]
        target_indices = target_indices[sorting_indices]

        expected_query_indices = torch.tensor([0, 1, 2, 3], device=device)
        expected_target_indices = torch.tensor([1, 0, 1, 3], device=device)

        assert torch.equal(query_indices, expected_query_indices)
        assert torch.equal(target_indices, expected_target_indices)

    def test_empty_target(self, device):
        matcher = One2ManyMatcher()

        matching_masks = torch.empty((0, 5), dtype=torch.bool, device=device)

        query_indices, target_indices = matcher(matching_masks)

        assert len(query_indices) == 0
        assert len(target_indices) == 0

    def test_invalid_matching_mask(self, device):
        matcher = One2ManyMatcher()

        matching_masks = torch.tensor(
            [
                [True, False, True],
                [False, True, True],
            ],
            dtype=torch.bool,
            device=device,
        )

        with pytest.raises(RuntimeError):
            matcher(matching_masks)
