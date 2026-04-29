"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.TreeisoNetQueryInitializer"""

import pytest
import torch

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import TreeisoNetQueryInitializer


class TestTreeisoNetQueryInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.TreeisoNetQueryInitializer"""

    @pytest.mark.parametrize("use_stem_positions", (True, False))
    @pytest.mark.parametrize("feature_pooling_method", ("mean", "max", "sum"))
    @pytest.mark.parametrize("num_stems", (0, 4))
    @pytest.mark.parametrize("num_classes", (0, 4))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initializer(  # pylint: disable=too-many-locals
        self, use_stem_positions: bool, feature_pooling_method: str, num_stems: int, num_classes: int, device: str
    ):
        num_batches = 2
        input_channels = 16
        embedding_dim = 32

        semantic_labels = []
        points = []
        point_cloud_sizes_list = []

        for _ in range(num_batches):
            center_pos = [0, 0, 0.5]
            point_cloud_size = 0

            for _ in range(num_stems if num_stems != 0 else 3):
                center = torch.tensor(center_pos, device=device)

                if num_stems != 0:
                    stem_points = (torch.rand(30, 3, device=device) - 0.5) * 0.5 + center
                    points.append(stem_points)
                    semantic_labels.append(torch.zeros(len(stem_points), dtype=torch.long, device=device))
                    point_cloud_size += len(stem_points)

                points.append((torch.rand(20, 3, device=device) - 0.5) * 2 + center)
                semantic_labels.append(torch.ones((20,), dtype=torch.long, device=device))
                point_cloud_size += 20

                center_pos[0] += 2
                center_pos[1] += 2

            point_cloud_sizes_list.append(point_cloud_size)

        points = torch.cat(points)
        semantic_labels = torch.cat(semantic_labels)

        backbone_features = torch.rand((points.size(0), input_channels), device=device)
        point_cloud_sizes = torch.tensor(point_cloud_sizes_list, dtype=torch.long, device=device)
        batch_indices = torch.arange(0, num_batches, device=device).repeat_interleave(point_cloud_sizes)

        class_to_id = {"stem": 0, "crown": 1}

        query_initializer = TreeisoNetQueryInitializer(
            input_channels,
            embedding_dim,
            num_classes,
            grid_size=0.2,
            class_to_id=class_to_id,
            target_classes=["stem"],
            max_connection_distance=0.5,
            feature_pooling_method=feature_pooling_method,
            use_stem_positions=use_stem_positions,
        ).to(device)

        queries, selected_indices_list = query_initializer(
            points, backbone_features, semantic_labels, batch_indices, point_cloud_sizes
        )

        assert len(queries) == num_batches
        assert len(selected_indices_list) == num_batches
        for query in queries:
            assert query.shape == (num_stems + num_classes, embedding_dim)
        for selected_indices in selected_indices_list:
            assert selected_indices.shape == (num_stems,)

    def test_invalid_feature_pooling_method_method(self):
        with pytest.raises(ValueError):
            TreeisoNetQueryInitializer(
                16,
                32,
                2,
                grid_size=0.2,
                class_to_id={"stem": 0, "crown": 1},
                target_classes=["crown"],
                max_connection_distance=0.5,
                feature_pooling_method="invalid",
            )

    def test_empty_target_classes(self):
        with pytest.raises(ValueError):
            TreeisoNetQueryInitializer(
                16,
                32,
                2,
                grid_size=0.2,
                class_to_id={"stem": 0, "crown": 1},
                target_classes=[],
                max_connection_distance=0.5,
                feature_pooling_method="max",
            )
