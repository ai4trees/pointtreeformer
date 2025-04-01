"""Tests for pointtorch_dev.models.blocks.point_transformers.PDNorm."""

import pytest
import torch
from torch import nn

from pointtorch_dev.models.blocks.point_transformers._prompt_driven_normalization import PDNorm


class TestPDNorm:
    """Tests for pointtorch_dev.models.blocks.point_transformers.PDNorm."""

    def test_invalid_condition(self):
        feature_dim = 16
        conditions = ("dataset1",)
        norm_layer = nn.BatchNorm1d
        pdnorm = PDNorm(feature_dim, norm_layer, conditions=conditions, decouple=True, adaptive=False)

        features = torch.randn(10, feature_dim)
        condition = "invalid_dataset"
        with pytest.raises(KeyError):
            pdnorm(features, condition)

    def test_missing_context(self):
        feature_dim = 16
        conditions = ("test_condition",)
        features = torch.randn(10, feature_dim)
        condition = "test_condition"
        pdnorm = PDNorm(feature_dim, nn.BatchNorm1d, conditions=conditions, decouple=False, adaptive=True)
        with pytest.raises(ValueError):
            pdnorm(features, condition)

    def test_decoupled_normalization(self):
        feature_dim = 16
        conditions = ("dataset1", "dataset2")
        norm_layer = nn.BatchNorm1d
        pdnorm = PDNorm(feature_dim, norm_layer, conditions=conditions, decouple=True, adaptive=False)

        features = torch.randn(10, feature_dim)
        condition = "dataset1"
        output = pdnorm(features, condition)
        assert output.shape == features.shape

    def test_decoupled_and_adaptive_normalization(self):
        feature_dim = 16
        context_dim = 8
        conditions = ("dataset1", "dataset2")
        norm_layer = nn.BatchNorm1d
        pdnorm = PDNorm(
            feature_dim, norm_layer, context_dim=context_dim, conditions=conditions, decouple=True, adaptive=True
        )

        features = torch.randn(10, feature_dim)
        context = torch.randn(10, context_dim)
        condition = "dataset2"
        output = pdnorm(features, condition, context)

        assert output.shape == features.shape
