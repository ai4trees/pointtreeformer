"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.ForestFormer3DQueryInitializer."""

import numpy as np
import torch
import pytest

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import ForestFormer3DQueryInitializer


class TestForestFormer3DQueryInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.ForestFormer3DQueryInitializer."""

    @pytest.mark.parametrize("use_semantic_labels", (True, False))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initialization(self, use_semantic_labels: bool, device: str):  # pylint: disable=too-many-locals
        num_input_points = 7
        input_channels = 32
        embeddding_dim = 64
        num_classes = 3
        num_instance_queries = 2
        class_to_id = {"non-tree": 0, "tree": 1}
        target_classes = ["tree"]

        query_initializer = ForestFormer3DQueryInitializer(
            input_channels,
            embeddding_dim,
            num_classes,
            num_instance_queries,
            class_to_id=class_to_id if use_semantic_labels else None,
            target_classes=target_classes if use_semantic_labels else None,
        ).to(device)

        backbone_features = torch.randn((num_input_points, input_channels), dtype=torch.float, device=device)
        instance_embeddings = torch.tensor(
            [[0, 1, 0, 0], [0, 0, 0, 0], [0.1, 0, 0, 0], [0, 0, 0, 0], [9, 0, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0]],
            dtype=torch.float,
            device=device,
        )
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([3, 4], dtype=torch.long, device=device)
        batch_size = len(point_cloud_sizes)

        if use_semantic_labels:
            semantic_labels = torch.tensor([0, 1, 1, 1, 0, 1, 1], dtype=torch.long, device=device)
        else:
            semantic_labels = None

        queries, selected_indices = query_initializer(
            backbone_features, instance_embeddings, batch_indices, point_cloud_sizes, semantic_labels=semantic_labels
        )

        assert len(queries) == batch_size
        assert len(selected_indices) == batch_size

        assert queries[0].shape == (num_instance_queries + num_classes, embeddding_dim)
        assert queries[1].shape == (num_instance_queries + num_classes, embeddding_dim)

        if use_semantic_labels:
            assert sorted(selected_indices[0].cpu().tolist()) == [1, 2]
            assert np.isin(selected_indices[1].cpu().numpy(), [0, 2]).sum() == 1
            assert 3 in selected_indices[1].cpu().numpy()
        else:
            assert 0 in selected_indices[0]
            assert 1 in selected_indices[0] or 2 in selected_indices[0]
            assert 1 in selected_indices[1]

    def test_missing_class_to_id(self):
        with pytest.raises(ValueError):
            ForestFormer3DQueryInitializer(
                input_channels=32,
                embedding_dim=64,
                num_classes=3,
                num_instance_queries=2,
                class_to_id=None,
                target_classes=["tree"],
            )

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_missing_semantic_labels(self, device: str):  # pylint: disable=too-many-locals
        """Test that ValueError is raised when semantic_labels are required but not provided."""
        num_input_points = 7
        input_channels = 32
        class_to_id = {"non-tree": 0, "tree": 1}

        query_initializer = ForestFormer3DQueryInitializer(
            input_channels,
            embedding_dim=64,
            num_classes=3,
            num_instance_queries=2,
            class_to_id=class_to_id,
            target_classes=["tree"],
        ).to(device)

        backbone_features = torch.randn((num_input_points, input_channels), dtype=torch.float, device=device)
        instance_embeddings = torch.randn((num_input_points, 4), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([3, 4], dtype=torch.long, device=device)

        with pytest.raises(ValueError):
            query_initializer(
                backbone_features, instance_embeddings, batch_indices, point_cloud_sizes, semantic_labels=None
            )

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    @pytest.mark.parametrize("both_batch_items_empty", (True, False))
    def test_empty_target_class(self, both_batch_items_empty: bool, device: str):
        input_channels = 32
        embedding_dim = 64
        num_classes = 3
        num_instance_queries = 2

        query_initializer = ForestFormer3DQueryInitializer(
            input_channels,
            embedding_dim,
            num_classes,
            num_instance_queries,
            class_to_id={"non-tree": 0, "tree": 1},
            target_classes=["tree"],
        ).to(device)

        backbone_features = torch.randn((6, input_channels), dtype=torch.float, device=device)
        instance_embeddings = torch.randn((6, 5), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([3, 3], dtype=torch.long, device=device)

        if both_batch_items_empty:
            semantic_labels = torch.zeros(len(backbone_features), dtype=torch.long, device=device)
        else:
            semantic_labels = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long, device=device)

        queries, selected_indices = query_initializer(
            backbone_features, instance_embeddings, batch_indices, point_cloud_sizes, semantic_labels=semantic_labels
        )

        assert len(queries) == 2
        assert len(selected_indices) == 2

        assert queries[0].shape == (num_classes, embedding_dim)
        assert len(selected_indices[0]) == 0

        if both_batch_items_empty:
            assert queries[1].shape == (num_classes, embedding_dim)
            assert len(selected_indices[1]) == 0
        else:
            assert queries[1].shape == (num_instance_queries + num_classes, embedding_dim)
            assert torch.all((selected_indices[1] >= 0) & (selected_indices[1] < point_cloud_sizes[1]))
