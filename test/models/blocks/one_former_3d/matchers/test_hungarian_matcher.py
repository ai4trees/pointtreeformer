"""Tests for pointtorch_dev.models.blocks.oneformer_3d.matchers.HungarianMatcher."""

import numpy as np
import pytest
import torch

from pointtorch_dev.models.blocks.one_former_3d.matchers import HungarianMatcher


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
class TestHungarianMatcher:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.matchers.HungarianMatcher."""

    def test_perfect_matching(self, device):
        predicted_mask_logits = torch.tensor([[0.0, 10.0], [10.0, 0.0]], dtype=torch.float, device=device)
        target_masks = torch.tensor([[1, 0], [0, 1]], dtype=torch.long, device=device)
        matcher = HungarianMatcher()
        query_indices, target_indices = matcher(predicted_mask_logits, target_masks)

        sorting_indices = torch.argsort(query_indices)
        query_indices = query_indices[sorting_indices]
        target_indices = target_indices[sorting_indices]

        np.testing.assert_array_equal([0, 1], query_indices.cpu().numpy())
        np.testing.assert_array_equal([1, 0], target_indices.cpu().numpy())

    def test_empty_target(self, device):
        predicted_mask_logits = torch.randn(2, 3, dtype=torch.float, device=device)
        target_masks = torch.empty((0, 3), dtype=torch.long, device=device)
        matcher = HungarianMatcher()
        query_indices, target_indices = matcher(predicted_mask_logits, target_masks)
        assert query_indices.numel() == 0
        assert target_indices.numel() == 0

    def test_empty_prediction(self, device):
        predicted_mask_logits = torch.empty((0, 3), dtype=torch.float, device=device)
        target_masks = torch.randint(0, 2, (2, 3), dtype=torch.long, device=device)
        matcher = HungarianMatcher()
        query_indices, target_indices = matcher(predicted_mask_logits, target_masks)
        assert query_indices.numel() == 0
        assert target_indices.numel() == 0

    def test_more_target_instances_than_queries(self, device):
        predicted_mask_logits = torch.tensor([[10.0, 0]], dtype=torch.float, device=device)
        target_masks = torch.tensor([[1, 0], [0, 1]], dtype=torch.long, device=device)
        matcher = HungarianMatcher()
        query_indices, target_indices = matcher(predicted_mask_logits, target_masks)
        assert query_indices.shape == target_indices.shape == (1,)
        assert query_indices.item() == 0
        assert target_indices.item() == 0

    def test_nan_in_predicted_masks_is_handled(self, device):
        predicted_mask_logits = torch.tensor([[float("nan"), 1.0], [0.0, 1.0]], dtype=torch.float, device=device)
        target_masks = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=device)
        matcher = HungarianMatcher()
        query_indices, target_indices = matcher(predicted_mask_logits, target_masks)

        sorting_indices = torch.argsort(query_indices)
        query_indices = query_indices[sorting_indices]
        target_indices = target_indices[sorting_indices]

        np.testing.assert_array_equal([0, 1], query_indices.cpu().numpy())
        np.testing.assert_array_equal([1, 0], target_indices.cpu().numpy())

    def test_all_zero_masks(self, device):
        predicted_mask_logits = torch.zeros(2, 3, device=device)
        target_masks = torch.zeros(2, 3, device=device)
        matcher = HungarianMatcher()
        query_indices, target_indices = matcher(predicted_mask_logits, target_masks)
        assert set(query_indices.cpu().numpy()) == {0, 1}
        assert set(target_indices.cpu().numpy()) == {0, 1}

    def test_all_zero_cost_weights(self, device):
        predicted_mask_logits = torch.randint(
            0,
            2,
            (
                3,
                4,
            ),
            dtype=torch.float,
            device=device,
        )
        target_masks = torch.randint(0, 2, (2, 4), device=device)
        matcher = HungarianMatcher(bce_cost_weight=0.0, dice_cost_weight=0.0)
        query_indices, target_indices = matcher(predicted_mask_logits, target_masks)
        assert query_indices.shape == target_indices.shape == (2,)
        assert len(torch.unique(query_indices)) == 2 and len(torch.unique(target_indices)) == 2

    def test_invalid_shapes(self, device: str):
        matcher = HungarianMatcher()
        mask_logits = torch.randn((3, 10), device=device, dtype=torch.float)
        target_instance_masks = torch.randint(0, 2, (3, 5), dtype=torch.long, device=device)

        with pytest.raises(ValueError):
            matcher(mask_logits, target_instance_masks)
