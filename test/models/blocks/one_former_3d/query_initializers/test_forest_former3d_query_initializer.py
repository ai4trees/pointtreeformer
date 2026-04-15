"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.ForestFormer3DQueryInitializer."""

from typing import Any, Dict

import numpy as np
import torch
import pytest

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import ForestFormer3DQueryInitializer
from test.models._generate_data import generate_grid_points  # pylint: disable=wrong-import-order


class TestForestFormer3DQueryInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.ForestFormer3DQueryInitializer."""

    @pytest.mark.parametrize("use_semantic_labels", (True, False))
    @pytest.mark.parametrize("use_other_queries", (True, False))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initialization(
        self, use_semantic_labels: bool, use_other_queries: bool, device: str
    ):  # pylint: disable=too-many-locals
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

        if use_other_queries:
            other_query_indices = [
                torch.tensor([0], dtype=torch.long, device=device),
                torch.tensor([1], dtype=torch.long, device=device),
            ]
        else:
            other_query_indices = None

        queries, selected_indices = query_initializer(
            backbone_features,
            instance_embeddings,
            batch_indices,
            point_cloud_sizes,
            semantic_labels=semantic_labels,
            other_query_indices=other_query_indices,
        )

        assert len(queries) == batch_size
        assert len(selected_indices) == batch_size

        assert queries[0].shape == (num_instance_queries + num_classes, embeddding_dim)
        assert queries[1].shape == (num_instance_queries + num_classes, embeddding_dim)

        if use_semantic_labels or use_other_queries:
            assert sorted(selected_indices[0].cpu().tolist()) == [1, 2]
            assert np.isin(selected_indices[1].cpu().numpy(), [0, 2]).sum() == 1
            assert 3 in selected_indices[1].cpu().numpy()
        else:
            assert 0 in selected_indices[0]
            assert 1 in selected_indices[0] or 2 in selected_indices[0]
            assert 1 in selected_indices[1]

    @pytest.mark.parametrize("num_points_not_covered_by_other_queries", (0, 1, 3))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_other_queries(
        self, num_points_not_covered_by_other_queries: int, device: str
    ):  # pylint: disable=too-many-locals
        num_input_points = 8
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
            class_to_id=class_to_id,
            target_classes=target_classes,
        ).to(device)

        backbone_features = torch.randn((num_input_points, input_channels), dtype=torch.float, device=device)
        instance_embeddings = torch.tensor(
            [
                [0, 1, 0, 0],
                [0, 0, 0, 0],
                [0.1, 0, 0, 0],
                [0, 0, 0, 0],
                [9, 0, 0, 0],
                [1, 0, 0, 0],
                [3, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=torch.float,
            device=device,
        )
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([3, 4, 1], dtype=torch.long, device=device)
        batch_size = len(point_cloud_sizes)

        semantic_labels = torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.long, device=device)

        other_query_indices = None
        if num_points_not_covered_by_other_queries == 0:
            other_query_indices = [
                torch.tensor([0, 1, 2], dtype=torch.long, device=device),
                torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device),
                torch.tensor([], dtype=torch.long, device=device),
            ]
        elif num_points_not_covered_by_other_queries == 1:
            other_query_indices = [
                torch.tensor([0, 2], dtype=torch.long, device=device),
                torch.tensor([0, 1, 3], dtype=torch.long, device=device),
                torch.tensor([], dtype=torch.long, device=device),
            ]
        elif num_points_not_covered_by_other_queries == 3:
            other_query_indices = [
                torch.tensor([], dtype=torch.long, device=device),
                torch.tensor([0], dtype=torch.long, device=device),
                torch.tensor([], dtype=torch.long, device=device),
            ]

        queries, selected_indices = query_initializer(
            backbone_features,
            instance_embeddings,
            batch_indices,
            point_cloud_sizes,
            semantic_labels=semantic_labels,
            other_query_indices=other_query_indices,
        )

        print("selected_indices", selected_indices)

        assert len(queries) == batch_size
        assert len(selected_indices) == batch_size

        if num_points_not_covered_by_other_queries == 0:
            assert queries[0].shape == (num_classes, embeddding_dim)
            assert queries[1].shape == (num_classes, embeddding_dim)
            assert len(selected_indices[0]) == 0
            assert len(selected_indices[1]) == 0
        elif num_points_not_covered_by_other_queries == 1:
            assert queries[0].shape == (1 + num_classes, embeddding_dim)
            assert queries[1].shape == (1 + num_classes, embeddding_dim)
            assert sorted(selected_indices[0].cpu().tolist()) == [1]
            assert sorted(selected_indices[1].cpu().tolist()) == [2]
        elif num_points_not_covered_by_other_queries == 3:
            assert queries[0].shape == (num_instance_queries + num_classes, embeddding_dim)
            assert queries[1].shape == (num_instance_queries + num_classes, embeddding_dim)
            assert 0 not in selected_indices[1]
        assert queries[2].shape == (num_classes, embeddding_dim)

    @pytest.mark.parametrize(
        "empty_xyz, empty_terrain, empty_understory",
        ((False, False, False), (True, True, True), (False, True, False), (False, False, True)),
    )
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_adaptive_num_queries(
        self, empty_xyz: bool, empty_terrain: bool, empty_understory: bool, device: str
    ):  # pylint: disable=too-many-locals
        num_classes = 3
        max_num_instance_queries = 10

        query_initializer = ForestFormer3DQueryInitializer(
            input_channels=32,
            embedding_dim=64,
            num_classes=num_classes,
            num_instance_queries=2,
            adaptive_num_instance_queries=True,
            class_to_id={"ground": 0, "tree": 1},
            terrain_classes=["ground"],
            min_num_instance_queries=0,
            max_num_instance_queries=max_num_instance_queries,
            understory_density_min_height=0.5,
            understory_density_max_height=3.0,
            understory_density_grid_size=1.0,
        ).to(device)

        if empty_xyz or empty_terrain:
            terrain_xyz = torch.empty((0, 3), dtype=torch.float, device=device)
        else:
            terrain_xy = torch.from_numpy(generate_grid_points((100, 100), point_spacing=0.5)).to(device)
            terrain_xyz = torch.cat(
                (terrain_xy, torch.zeros((len(terrain_xy), 1), dtype=torch.float, device=device)), dim=1
            )

        if empty_xyz or empty_understory:
            understory_xyz = torch.empty((0, 3), dtype=torch.float, device=device)
        else:
            understory_xy = torch.from_numpy(generate_grid_points((50, 50), point_spacing=0.5)).to(device)
            understory_xyz = torch.cat(
                (understory_xy, torch.ones((len(understory_xy), 1), dtype=torch.float, device=device)), dim=1
            )

        input_xyz = torch.cat((terrain_xyz, understory_xyz), dim=0)

        point_cloud_sizes = torch.tensor([len(input_xyz)], dtype=torch.long, device=device)
        batch_indices = torch.zeros((len(input_xyz),), dtype=torch.long, device=device)

        semantic_labels = torch.cat(
            (
                torch.zeros(len(terrain_xyz), dtype=torch.long, device=device),
                torch.ones(len(understory_xyz), dtype=torch.long, device=device),
            )
        )
        backbone_features = torch.randn((len(input_xyz), 32), dtype=torch.float, device=device)
        instance_embeddings = torch.cat(
            (
                torch.arange(len(input_xyz), dtype=torch.float, device=device).unsqueeze(1),
                torch.zeros((len(input_xyz), 4), dtype=torch.float, device=device),
            ),
            dim=1,
        )

        if empty_xyz or empty_terrain or empty_understory:
            expected_num_instance_queries = 0
        else:
            expected_num_instance_queries = int(np.ceil(0.25 * max_num_instance_queries))

        queries, selected_indices = query_initializer(
            backbone_features,
            instance_embeddings,
            batch_indices,
            point_cloud_sizes,
            semantic_labels=semantic_labels,
            input_xyz=input_xyz,
        )

        assert len(queries) == 1
        assert queries[0].shape == (expected_num_instance_queries + num_classes, 64)
        assert len(selected_indices[0]) == expected_num_instance_queries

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

    @pytest.mark.parametrize(
        "overwrite_kwargs",
        (
            {"class_to_id": None},
            {"terrain_classes": None},
            {"min_num_instance_queries": -1},
            {"min_num_instance_queries": None},
            {"max_num_instance_queries": None},
            {"min_num_instance_queries": 2, "max_num_instance_queries": 1},
            {"understory_density_min_height": -1},
            {"understory_density_min_height": None},
            {"understory_density_max_height": None},
            {"understory_density_grid_size": None},
            {"understory_density_grid_size": -1},
            {"understory_density_min_height": 2.0, "understory_density_max_height": 1.0},
        ),
    )
    def test_invalid_adaptive_query_config(self, overwrite_kwargs: Dict[str, Any]):

        kwargs = {
            "class_to_id": {"ground": 0, "tree": 1},
            "terrain_classes": ["ground"],
            "min_num_instance_queries": 2,
            "max_num_instance_queries": 10,
            "understory_density_min_height": 0.5,
            "understory_density_max_height": 3.0,
            "understory_density_grid_size": 1.0,
        }
        kwargs.update(overwrite_kwargs)

        with pytest.raises(ValueError):
            ForestFormer3DQueryInitializer(
                input_channels=32,
                embedding_dim=64,
                num_classes=3,
                num_instance_queries=2,
                adaptive_num_instance_queries=True,
                **kwargs,
            )

    @pytest.mark.parametrize(
        "kwargs, provide_semantic_labels, provide_xyz",
        (
            ({"target_classes": ["tree"]}, False, False),
            (
                {
                    "adaptive_num_instance_queries": True,
                    "terrain_classes": ["non-tree"],
                    "min_num_instance_queries": 1,
                    "max_num_instance_queries": 10,
                    "understory_density_min_height": 1.0,
                    "understory_density_max_height": 3.0,
                    "understory_density_grid_size": 1.0,
                    "provide_semantic_labels": False,
                    "provide_xyz": True,
                },
                False,
                True,
            ),
            (
                {
                    "adaptive_num_instance_queries": True,
                    "terrain_classes": ["non-tree"],
                    "min_num_instance_queries": 1,
                    "max_num_instance_queries": 10,
                    "understory_density_min_height": 1.0,
                    "understory_density_max_height": 3.0,
                    "understory_density_grid_size": 1.0,
                    "provide_semantic_labels": True,
                    "provide_xyz": False,
                },
                True,
                False,
            ),
        ),
    )
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_missing_semantic_labels_or_xyz(
        self, kwargs: Dict[str, Any], provide_semantic_labels: bool, provide_xyz: bool, device: str
    ):  # pylint: disable=too-many-locals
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
            **kwargs,
        ).to(device)

        backbone_features = torch.randn((num_input_points, input_channels), dtype=torch.float, device=device)
        instance_embeddings = torch.randn((num_input_points, 4), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([3, 4], dtype=torch.long, device=device)

        semantic_labels = None
        input_xyz = None

        if provide_xyz:
            input_xyz = torch.randn((num_input_points, 3), dtype=torch.float, device=device)
        if provide_semantic_labels:
            semantic_labels = torch.randint(0, 3, (num_input_points,), dtype=torch.long, device=device)

        with pytest.raises(ValueError):
            query_initializer(
                backbone_features,
                instance_embeddings,
                batch_indices,
                point_cloud_sizes,
                semantic_labels=semantic_labels,
                input_xyz=input_xyz,
            )

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    @pytest.mark.parametrize("both_batch_items_empty", (True,))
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
