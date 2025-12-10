"""Tests for pointtorch_dev.models.blocks.oneformer_3d.matchers.SparseMatcher."""

import pytest

import numpy as np
import torch

from pointtorch_dev.models.blocks.one_former_3d.matchers import SparseMatcher


@pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
class TestSparseMatcher:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.matchers.SparseMatcher."""

    def test_matching(self, device: str):
        matcher = SparseMatcher(topk=1)

        predicted_mask_logits = torch.tensor(
            [[1000, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1000, 1000, 0], [0, 0, 1000, 0, 0]],
            dtype=torch.float,
            device=device,
        )  # (Q, N)
        target_instance_masks = torch.tensor(
            [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], dtype=torch.long, device=device
        )  # (I, N)

        expected_query_indices = np.array([0, 2])
        expected_target_indices = np.array([0, 1])

        query_indices, target_indices = matcher(predicted_mask_logits, target_instance_masks)

        sorting_indices = torch.argsort(query_indices)
        query_indices = query_indices[sorting_indices]
        target_indices = target_indices[sorting_indices]

        np.testing.assert_array_equal(expected_query_indices, query_indices.cpu().numpy())
        np.testing.assert_array_equal(expected_target_indices, target_indices.cpu().numpy())

    @pytest.mark.parametrize("masked", (True, False))
    def test_larger_topk(self, masked: bool, device: str):
        matcher = SparseMatcher(topk=2)

        predicted_mask_logits = torch.tensor(
            [[1000, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1000, 1000, 0], [0, 0, 1000, 800, 0], [1000, 1000, 0, 0, 0]],
            dtype=torch.float,
            device=device,
        )  # (Q, N)
        target_instance_masks = torch.tensor(
            [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], dtype=torch.long, device=device
        )  # (I, N)

        if masked:
            matching_masks = torch.tensor(
                [[False, False, False, False, True], [False, False, True, True, False]], dtype=torch.bool, device=device
            )

            expected_query_indices = np.array([2, 3, 4])
            expected_target_indices = np.array([1, 1, 0])
        else:
            matching_masks = None

            expected_query_indices = np.array([0, 2, 3, 4])
            expected_target_indices = np.array([0, 1, 1, 0])

        query_indices, target_indices = matcher(
            predicted_mask_logits, target_instance_masks, matching_masks=matching_masks
        )

        sorting_indices = torch.argsort(query_indices)
        query_indices = query_indices[sorting_indices]
        target_indices = target_indices[sorting_indices]

        np.testing.assert_array_equal(expected_query_indices, query_indices.cpu().numpy())
        np.testing.assert_array_equal(expected_target_indices, target_indices.cpu().numpy())

    def test_ambigous_matching(self, device: str):
        matcher = SparseMatcher(topk=1)

        predicted_mask_logits = torch.tensor(
            [[1000, 0, 0, 0, 0], [0, 1000, 0, 0, 0]], dtype=torch.float, device=device
        )  # (Q, N)
        target_instance_masks = torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.long, device=device)  # (I, N)

        query_indices, target_indices = matcher(predicted_mask_logits, target_instance_masks)

        assert len(query_indices) == 1
        assert len(target_indices) == 1

        assert query_indices in [0, 1]

    def test_query_masking(self, device: str):
        matcher = SparseMatcher(topk=1)

        predicted_mask_logits = torch.tensor(
            [[1000, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1000, 1000, 0, 0, 0], [0, 0, 1000, 0, 0]],
            dtype=torch.float,
            device=device,
        )  # (Q, N)
        target_instance_masks = torch.tensor(
            [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], dtype=torch.long, device=device
        )  # (I, N)
        matching_masks = torch.tensor([[True, True, False, False], [False, False, True, True]], device=device)

        expected_query_indices = np.array([0, 3])
        expected_target_indices = np.array([0, 1])

        query_indices, target_indices = matcher(
            predicted_mask_logits, target_instance_masks, matching_masks=matching_masks
        )

        sorting_indices = torch.argsort(query_indices)
        query_indices = query_indices[sorting_indices]
        target_indices = target_indices[sorting_indices]

        np.testing.assert_array_equal(expected_query_indices, query_indices.cpu().numpy())
        np.testing.assert_array_equal(expected_target_indices, target_indices.cpu().numpy())

    def test_empty_queries(self, device: str):
        matcher = SparseMatcher(topk=1)

        mask_logits = torch.tensor([], device=device, dtype=torch.float)  # (Q, N)
        target_instance_masks = torch.tensor(
            [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], dtype=torch.long, device=device
        )  # (I, N)

        query_indices, target_indices = matcher(mask_logits, target_instance_masks)

        assert len(query_indices) == 0
        assert len(target_indices) == 0

    def test_empty_gt_instances(self, device: str):
        matcher = SparseMatcher(topk=1)

        mask_logits = torch.tensor([[1000, 0, 0, 0, 0], [0, 1, 0, 0, 0]], device=device, dtype=torch.float)  # (Q, N)
        target_instance_masks = torch.tensor([], dtype=torch.long, device=device)  # (I, N)

        query_indices, target_indices = matcher(mask_logits, target_instance_masks)

        assert len(query_indices) == 0
        assert len(target_indices) == 0

    def test_invalid_shapes(self, device: str):
        matcher = SparseMatcher(topk=1)
        mask_logits = torch.randn((3, 10), device=device, dtype=torch.float)
        target_instance_masks = torch.randint(0, 2, (3, 5), dtype=torch.long, device=device)

        with pytest.raises(ValueError):
            matcher(mask_logits, target_instance_masks)
