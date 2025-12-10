"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.LearnedQueriesInitializer"""

import pytest
import torch

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import LearnedQueriesInitializer


class TestLearnedQueryInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.LearnedQueriesInitializer"""

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initializer(self, device: str):
        embedding_dim = 32
        num_classes = 3
        num_instance_queries = 12
        batch_size = 4

        query_initializer = LearnedQueriesInitializer(
            embedding_dim=embedding_dim, num_classes=num_classes, num_instance_queries=num_instance_queries
        ).to(device=device)

        min_voxels_per_batch_item = 10
        max_voxels_per_batch_item = 100

        point_cloud_sizes = torch.randint(
            min_voxels_per_batch_item, max_voxels_per_batch_item, (batch_size,), device=device, dtype=torch.long
        )

        queries = query_initializer(point_cloud_sizes)

        assert len(queries) == batch_size
        for batch_idx in range(batch_size):
            assert queries[batch_idx].shape == (num_classes + num_instance_queries, embedding_dim)
