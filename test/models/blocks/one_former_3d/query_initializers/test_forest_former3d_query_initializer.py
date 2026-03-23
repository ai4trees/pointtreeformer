"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.ForestFormer3DQueryInitializer."""

import numpy as np
import torch
import pytest

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import ForestFormer3DQueryInitializer


class TestForestFormer3DQueryInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.ForestFormer3DQueryInitializer."""

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initialization(self, device: str):  # pylint: disable=too-many-locals
        num_input_points = 7
        input_channels = 32
        embeddding_dim = 64
        num_classes = 3
        num_instance_queries = 2
        class_to_id = {"non-tree": 0, "tree": 1}
        ignore_classes = ["non-tree"]

        query_initializer = ForestFormer3DQueryInitializer(
            input_channels,
            embeddding_dim,
            num_classes,
            num_instance_queries,
            class_to_id=class_to_id,
            ignore_classes=ignore_classes,
        ).to(device)

        backbone_features = torch.randn((num_input_points, input_channels), dtype=torch.float, device=device)
        instance_embeddings = torch.tensor(
            [[0, 1, 0, 0], [0, 0, 0, 0], [0.1, 0, 0, 0], [0, 0, 0, 0], [9, 0, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0]],
            dtype=torch.float,
            device=device,
        )
        semantic_labels = torch.tensor([0, 1, 1, 1, 0, 1, 1], dtype=torch.long, device=device)
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([3, 4], dtype=torch.long, device=device)
        batch_size = len(point_cloud_sizes)

        queries, selected_indices = query_initializer(
            backbone_features, instance_embeddings, semantic_labels, batch_indices, point_cloud_sizes
        )

        assert len(queries) == batch_size
        assert len(selected_indices) == batch_size

        assert queries[0].shape == (num_instance_queries + num_classes, embeddding_dim)
        assert queries[1].shape == (num_instance_queries + num_classes, embeddding_dim)

        assert sorted(selected_indices[0].cpu().tolist()) == [1, 2]
        assert np.isin(selected_indices[1].cpu().numpy(), [0, 2]).sum() == 1
        assert 3 in selected_indices[1].cpu().numpy()
