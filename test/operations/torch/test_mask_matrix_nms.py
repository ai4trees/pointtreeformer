"""Tests for pointtorch_dev.operations.torch._mask_matrix_nms.mask_matrix_nms."""

from typing import Optional

import numpy as np
import pytest
import torch

from pointtorch_dev.operations.torch._mask_matrix_nms import mask_matrix_nms


@pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
class TestMaskMatrixNMS:
    """Tests for pointtorch_dev.operations.torch._mask_matrix_nms.mask_matrix_nms."""

    @pytest.mark.parametrize("kernel", ("linear", "gaussian"))
    @pytest.mark.parametrize("filter_threshold", (0.1, 0.5))
    @pytest.mark.parametrize("pass_mask_areas", (True, False))
    def test_non_max_suppression_gaussian(
        self, kernel: str, filter_threshold: float, pass_mask_areas: bool, device: str
    ):
        sigma = 2.0

        masks = torch.tensor(
            [
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1, 0],
                [0, 0, 0, 1, 1, 1],
            ],
            dtype=torch.long,
            device=device,
        )
        scores = torch.tensor([0.9, 0.8, 0.7, 0.6], dtype=torch.float, device=device)

        if pass_mask_areas:
            mask_areas = masks.sum(dim=1).float()
        else:
            mask_areas = None

        if filter_threshold == 0.5:
            expected_scores = np.array([0.9, 0.7], dtype=np.float32)
            expected_indices = np.array([0, 2], dtype=np.int64)
        else:
            if kernel == "linear":
                expected_scores = np.array([0.9, 0.7, 0.5 / 0.8 * 0.6, 0.8 / 3], dtype=np.float32)
            else:
                expected_scores = np.array(
                    [
                        0.9,
                        0.7,
                        np.exp(-sigma * (0.5**2)) / np.exp(-sigma * (0.2**2)) * 0.6,
                        np.exp(-sigma * (2 / 3) ** 2) / 1 * 0.8,
                    ],
                    dtype=np.float32,
                )
            expected_indices = np.array([0, 2, 3, 1], dtype=np.int64)

        expected_masks = masks[expected_indices].cpu().numpy()

        output_scores, output_masks, output_indices = mask_matrix_nms(
            masks,
            scores,
            filter_threshold=filter_threshold,
            mask_areas=mask_areas,
            kernel=kernel,
            sigma=sigma,
        )

        np.testing.assert_almost_equal(expected_scores, output_scores.cpu().numpy(), decimal=4)
        np.testing.assert_array_equal(expected_masks, output_masks.cpu().numpy())
        np.testing.assert_array_equal(expected_indices, output_indices.cpu().numpy())

    @pytest.mark.parametrize("max_instances_before_nms, max_instances_after_nms", ((3, 2), (None, 2), (2, None)))
    @pytest.mark.parametrize("filter_threshold", (0.1, 0.5))
    @pytest.mark.parametrize("kernel", ("linear", "gaussian"))
    def test_max_instances(
        self,
        max_instances_before_nms: Optional[int],
        max_instances_after_nms: Optional[int],
        filter_threshold: float,
        kernel: str,
        device: str,
    ):
        sigma = 2.0

        masks = torch.tensor(
            [
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1, 0],
                [0, 0, 0, 1, 1, 1],
            ],
            dtype=torch.long,
            device=device,
        )
        scores = torch.tensor([0.9, 0.8, 0.7, 0.6], dtype=torch.float, device=device)

        output_scores, output_masks, output_indices = mask_matrix_nms(
            masks,
            scores,
            filter_threshold=filter_threshold,
            max_instances_before_nms=max_instances_before_nms,
            max_instances_after_nms=max_instances_after_nms,
            kernel=kernel,
            sigma=sigma,
        )

        if max_instances_before_nms == 2:
            if filter_threshold == 0.5:
                expected_scores = np.array([0.9], dtype=np.float32)
                expected_indices = np.array([0], dtype=np.int64)
            else:
                if kernel == "linear":
                    expected_scores = np.array([0.9, 0.8 / 3], dtype=np.float32)
                    expected_indices = np.array([0, 1], dtype=np.int64)
                else:
                    expected_scores = np.array([0.9, np.exp(-sigma * (2 / 3) ** 2) / 1 * 0.8], dtype=np.float32)
                    expected_indices = np.array([0, 1], dtype=np.int64)
        else:
            expected_scores = np.array([0.9, 0.7], dtype=np.float32)
            expected_indices = np.array([0, 2], dtype=np.int64)

        expected_masks = masks[expected_indices].cpu().numpy()

        np.testing.assert_almost_equal(expected_scores, output_scores.cpu().numpy(), decimal=4)
        np.testing.assert_array_equal(expected_masks, output_masks.cpu().numpy())
        np.testing.assert_array_equal(expected_indices, output_indices.cpu().numpy())

    def test_no_valid_masks(self, device: str):
        masks = torch.tensor(
            [
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.long,
            device=device,
        )
        scores = torch.tensor([0.4, 0.3], dtype=torch.float, device=device)

        output_scores, output_masks, output_indices = mask_matrix_nms(masks, scores, filter_threshold=0.5)

        assert len(output_scores) == 0
        assert output_masks.shape == (0, 6)
        assert len(output_indices) == 0

    def test_empty_masks(self, device: str):
        masks = torch.tensor(
            [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
            device=device,
        )
        scores = torch.tensor([0.4, 0.3], dtype=torch.float, device=device)

        output_scores, output_masks, output_indices = mask_matrix_nms(masks, scores, filter_threshold=0.1)

        assert len(output_scores) == 0
        assert output_masks.shape == (0, 6)
        assert len(output_indices) == 0

    def test_empty_inputs(self, device: str):
        masks = torch.empty((0, 10), dtype=torch.long, device=device)
        scores = torch.tensor([], dtype=torch.float, device=device)

        output_scores, output_masks, output_indices = mask_matrix_nms(
            masks,
            scores,
            filter_threshold=0.5,
            max_instances_before_nms=None,
            max_instances_after_nms=None,
            mask_areas=None,
            kernel="linear",
        )

        assert len(output_scores) == 0
        assert output_masks.shape == (0, 10)
        assert len(output_indices) == 0

    @pytest.mark.parametrize("pass_mask_areas", (True, False))
    def test_invalid_score_length(self, pass_mask_areas: bool, device: str):
        masks = torch.randn((3, 10), dtype=torch.float, device=device)
        scores = torch.randn(2, dtype=torch.float, device=device)

        if pass_mask_areas:
            mask_areas = torch.randn(3, dtype=torch.float, device=device)
        else:
            mask_areas = None

        with pytest.raises(ValueError):
            mask_matrix_nms(masks, scores, mask_areas=mask_areas)

    def test_invalid_mask_areas_length(self, device: str):
        masks = torch.rand((3, 10), dtype=torch.float, device=device)
        scores = torch.rand(3, dtype=torch.float, device=device)
        mask_areas = torch.randn(2, dtype=torch.float, device=device)

        with pytest.raises(ValueError):
            mask_matrix_nms(masks, scores, mask_areas=mask_areas)

    def test_invalid_kernel_type(self, device: str):
        masks = torch.rand((3, 10), dtype=torch.float, device=device)
        scores = torch.rand(3, dtype=torch.float, device=device)

        with pytest.raises(ValueError):
            mask_matrix_nms(masks, scores, kernel="unsupported_kernel")
