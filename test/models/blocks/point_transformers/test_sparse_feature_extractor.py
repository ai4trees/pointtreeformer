"""Tests for pointtorch_dev.models.blocks.point_transformers.SparseFeatureExtractor."""

import numpy as np
import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers._sparse_feature_extractor import SparseFeatureExtractor
from pointtorch_dev.models.blocks.point_transformers.utils import sparsify_point_cloud


class TestPartSparseFeatureExtractor:
    """Tests for pointtorch_dev.models.blocks.point_transformers.SparseFeatureExtractor."""

    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, device: str):
        batch_size = 2
        neighborhood_size = 64
        point_count = batch_size * neighborhood_size
        feature_dim = 16
        grid_size = 0.8
        coords = torch.randn((point_count, 3), device=device)
        features = torch.randn((point_count, feature_dim), device=device)

        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        grid_coords = torch.div(coords - coords.min(0)[0], grid_size, rounding_mode="trunc").int()
        _, sparse_conv_points = sparsify_point_cloud(features, batch_indices, grid_coords)

        sfe = SparseFeatureExtractor()

        extracted_features = sfe(sparse_conv_points)

        np.testing.assert_array_equal(extracted_features.cpu().numpy(), features.cpu().numpy())
