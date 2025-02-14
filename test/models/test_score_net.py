"""Tests for pointtorch_dev.models.ScoreNet."""

from typing import List, Optional, Union

import numpy as np
import pytest
import torch

from pointtorch_dev.models import ScoreNet


class TestScoreNet:
    """Tests for pointtorch_dev.models.ScoreNet."""

    @pytest.mark.parametrize(
        "blocks, encoder_channels",
        [(None, None), (3, None), (None, 32), (3, 32), (None, [32, 64, 128]), (3, [32, 64, 128])],
    )
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, blocks: Optional[int], encoder_channels: Optional[Union[List[int], int]], device):
        input_channels = 32
        instance_sizes = torch.tensor([128, 200, 50], dtype=torch.long, device=device)
        instance_indices = torch.tensor([0] * 128 + [1] * 200 + [2] * 50, dtype=torch.long, device=device)
        instance_features = torch.randn((instance_sizes.sum(), input_channels), dtype=torch.float, device=device)

        score_net = ScoreNet(input_channels=input_channels, blocks=blocks, encoder_channels=encoder_channels).to(device)

        instance_scores = score_net(instance_features, instance_indices, instance_sizes)

        np.testing.assert_array_equal((len(instance_sizes)), instance_scores.shape)

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            score_net = ScoreNet(input_channels=32, blocks=2, encoder_channels=[32, 64, 128])
