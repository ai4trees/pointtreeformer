"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.CrownTopQueryInitializer."""

import torch
import pytest

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import CrownTopQueryInitializer


class TestCrownTopQueryInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.CrownTopQueryInitializer."""

    @pytest.mark.parametrize("include_crown_data_in_query", (True, False))
    @pytest.mark.parametrize("num_crowns", (4, 9))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initialization(
        self, include_crown_data_in_query: bool, num_crowns: int, device: str
    ):  # pylint: disable=too-many-locals
        num_classes = 3
        num_batches = 2
        input_channels = 16
        embedding_dim = 32

        side_length = int(num_crowns**0.5) * 2
        num_crowns = (side_length // 2) ** 2

        semantic_labels = []
        xyz = []

        for _ in range(num_batches):
            random_xyz = torch.zeros((40, 3), device=device)
            random_xyz[:, :2] = torch.rand((40, 2)) * side_length
            random_xyz[:, 2] = torch.rand(40) * 3
            xyz.append(random_xyz)
            semantic_labels.append(torch.tensor([0] * 20 + [1] * 20, dtype=torch.long, device=device))

            if num_crowns > 0:
                crown_xyz = []
                for i in range(0, side_length, 2):
                    for j in range(0, side_length, 2):
                        crown_xyz.append(torch.tensor([i, j, 5], device=device))
                xyz.append(torch.stack(crown_xyz, dim=0))
                semantic_labels.append(torch.ones((num_crowns,), dtype=torch.long, device=device))

        xyz = torch.cat(xyz)
        semantic_labels = torch.cat(semantic_labels)
        backbone_features = torch.rand((len(xyz), input_channels), device=device)
        batch_indices = torch.arange(0, num_batches, device=device, dtype=torch.long).repeat_interleave(40 + num_crowns)
        point_cloud_sizes = torch.full((num_batches,), 40 + num_crowns, dtype=torch.long, device=device)

        class_to_id = {"stem": 0, "crown": 1}

        kwargs = {
            "input_channels": input_channels,
            "embedding_dim": embedding_dim,
            "num_classes": num_classes,
            "grid_size": 0.2,
            "min_distance_crown_tops": 2,
            "min_points_crown_detection": 1,
            "min_tree_height": 2,
            "smooth_canopy_height_model": False,
            "smooth_sigma": 1,
            "include_crown_data_in_query": include_crown_data_in_query,
        }

        query_initializer_with_semantic_labels = CrownTopQueryInitializer(
            **kwargs, class_to_id=class_to_id, target_classes=["crown"]
        ).to(device)

        query_initializer_without_semantic_labels = CrownTopQueryInitializer(**kwargs).to(device)

        queries, selected_indices_list = query_initializer_with_semantic_labels(
            backbone_features, xyz, batch_indices, point_cloud_sizes, semantic_labels=semantic_labels
        )
        assert len(queries) == num_batches
        assert len(selected_indices_list) == num_batches
        for query in queries:
            assert query.shape == (num_crowns + num_classes, embedding_dim)
        for selected_indices in selected_indices_list:
            assert selected_indices.shape == (num_crowns,)

        queries, selected_indices_list = query_initializer_without_semantic_labels(
            backbone_features, xyz, batch_indices, point_cloud_sizes
        )
        assert len(queries) == num_batches
        assert len(selected_indices_list) == num_batches
        for query in queries:
            assert query.shape == (num_crowns + num_classes, embedding_dim)
        for selected_indices in selected_indices_list:
            assert selected_indices.shape == (num_crowns,)

    # all generated points are below the min_tree_height threshold, so no crowns should be found
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initialization_without_crowns(self, device: str):  # pylint: disable=too-many-locals
        num_classes = 3
        num_batches = 2
        input_channels = 16
        embedding_dim = 32
        side_length = 10
        semantic_labels = []
        xyz = []

        for _ in range(num_batches):
            random_xyz = torch.zeros((40, 3), device=device)
            random_xyz[:, 0:2] = torch.rand((40, 2)) * side_length
            random_xyz[:, 2] = torch.rand(40) * 3
            xyz.append(random_xyz)
            semantic_labels.append(torch.tensor([0] * 20 + [1] * 20, dtype=torch.long, device=device))

        xyz = torch.cat(xyz)
        semantic_labels = torch.cat(semantic_labels)
        backbone_features = torch.rand((xyz.size(0), input_channels), device=device)
        batch_indices = torch.arange(0, num_batches, device=device, dtype=torch.long).repeat_interleave(40)
        point_cloud_sizes = torch.full((num_batches,), 40, dtype=torch.long, device=device)

        class_to_id = {"stem": 0, "crown": 1}

        query_initializer = CrownTopQueryInitializer(
            input_channels,
            embedding_dim,
            num_classes,
            class_to_id=class_to_id,
            target_classes=["crown"],
            grid_size=0.2,
            min_distance_crown_tops=1,
            min_points_crown_detection=1,
            min_tree_height=4,
            smooth_canopy_height_model=False,
            smooth_sigma=1,
        ).to(device)

        queries, selected_indices_list = query_initializer(
            backbone_features, xyz, batch_indices, point_cloud_sizes, semantic_labels=semantic_labels
        )

        assert len(queries) == num_batches
        assert len(selected_indices_list) == num_batches
        for query in queries:
            assert query.shape == (num_classes, embedding_dim)
        for selected_indices in selected_indices_list:
            assert selected_indices.shape == (0,)

    @pytest.mark.parametrize("smooth", (True, False))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_height_model_smoothing(self, smooth: bool, device: str):
        num_classes = 2
        input_channels = 8
        embedding_dim = 16

        query_initializer_smooth = CrownTopQueryInitializer(
            input_channels,
            embedding_dim,
            num_classes,
            grid_size=1.0,
            min_distance_crown_tops=1.5,
            min_points_crown_detection=1,
            min_tree_height=0.0,
            smooth_canopy_height_model=smooth,
            smooth_sigma=5 if smooth else 0,
        ).to(device)

        xyz = torch.tensor([[0, 0, 0], [1, 0, 3], [2, 0, 2.9], [3, 0, 4]], dtype=torch.float, device=device)

        backbone_features = torch.rand((4, input_channels), device=device)
        batch_indices = torch.zeros(4, dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([4], dtype=torch.long, device=device)

        queries, selected_indices_list = query_initializer_smooth(
            backbone_features,
            xyz,
            batch_indices,
            point_cloud_sizes,
        )

        assert len(queries) == 1
        assert len(selected_indices_list) == 1

        if smooth:
            expected_crown_tops = 1
        else:
            expected_crown_tops = 2

        assert len(queries[0]) == num_classes + expected_crown_tops

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_empty_batch(self, device: str):
        num_classes = 3
        input_channels = 16
        embedding_dim = 32

        class_to_id = {"stem": 0, "crown": 1}

        query_initializer = CrownTopQueryInitializer(
            input_channels,
            embedding_dim,
            num_classes,
            class_to_id=class_to_id,
            grid_size=0.2,
            min_distance_crown_tops=1,
            min_points_crown_detection=1,
            min_tree_height=0.5,
            smooth_canopy_height_model=False,
        ).to(device)

        xyz = torch.empty((0, 3), device=device)
        backbone_features = torch.empty((0, input_channels), device=device)
        batch_indices = torch.empty((0,), dtype=torch.long, device=device)
        point_cloud_sizes = torch.empty((0,), dtype=torch.long, device=device)

        queries, selected_indices_list = query_initializer(
            backbone_features, xyz, batch_indices, point_cloud_sizes, semantic_labels=None
        )

        assert len(queries) == 0
        assert len(selected_indices_list) == 0

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_no_points_in_target_class(self, device: str):  # pylint: disable=too-many-locals
        num_classes = 3
        input_channels = 16
        embedding_dim = 32

        class_to_id = {"stem": 0, "crown": 1}

        query_initializer = CrownTopQueryInitializer(
            input_channels,
            embedding_dim,
            num_classes,
            class_to_id=class_to_id,
            target_classes=["crown"],
            grid_size=0.2,
            min_distance_crown_tops=1,
            min_points_crown_detection=1,
            min_tree_height=0.5,
            smooth_canopy_height_model=False,
        ).to(device)

        xyz = torch.rand((40, 3), device=device)
        xyz[:, 2] = torch.rand(40) * 5
        backbone_features = torch.rand((40, input_channels), device=device)
        batch_indices = torch.zeros(40, dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([40], dtype=torch.long, device=device)
        # All points labeled as stem (class 0), none as crown (class 1)
        semantic_labels = torch.zeros(40, dtype=torch.long, device=device)

        queries, selected_indices_list = query_initializer(
            backbone_features, xyz, batch_indices, point_cloud_sizes, semantic_labels=semantic_labels
        )

        assert len(queries) == 1
        assert len(selected_indices_list) == 1
        # Should return only semantic queries since no points match target class
        assert queries[0].shape == (num_classes, embedding_dim)
        assert len(selected_indices_list[0]) == 0

    @pytest.mark.parametrize("use_semantic_labels", (True, False))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_empty_and_nonempty_batch_items(  # pylint: disable=too-many-locals
        self, use_semantic_labels: bool, device: str
    ):
        num_classes = 3
        num_batches = 2
        input_channels = 16
        embedding_dim = 32

        class_to_id = {"stem": 0, "crown": 1}

        query_initializer = CrownTopQueryInitializer(
            input_channels,
            embedding_dim,
            num_classes,
            class_to_id=class_to_id,
            target_classes=["crown"] if use_semantic_labels else None,
            grid_size=0.5,
            min_distance_crown_tops=1,
            min_points_crown_detection=1,
            min_tree_height=1.0,
            smooth_canopy_height_model=False,
        ).to(device)

        # Batch 0: some points with no high peaks
        batch_0_xyz = torch.rand((30, 3), dtype=torch.float, device=device)
        batch_0_xyz[:, 2] *= 0.5  # Height 0-0.5 (below threshold)

        # Batch 1: points with identifiable crowns
        batch_1_xyz = torch.rand((30, 3), dtype=torch.float, device=device)
        batch_1_xyz[0] = torch.tensor([[5.0, 5.0, 3.0]], dtype=torch.float, device=device)

        xyz = torch.cat([batch_0_xyz, batch_1_xyz])
        backbone_features = torch.rand((60, input_channels), dtype=torch.float, device=device)
        batch_indices = torch.cat(
            [torch.zeros(30, dtype=torch.long, device=device), torch.ones(30, dtype=torch.long, device=device)]
        )
        point_cloud_sizes = torch.tensor([30, 30], dtype=torch.long, device=device)

        semantic_labels = None
        if use_semantic_labels:
            semantic_labels = torch.tensor(
                [0] * len(batch_0_xyz) + [1] * len(batch_1_xyz), dtype=torch.long, device=device
            )

        queries, selected_indices_list = query_initializer(
            backbone_features, xyz, batch_indices, point_cloud_sizes, semantic_labels=semantic_labels
        )

        assert len(queries) == num_batches
        assert len(selected_indices_list) == num_batches
        # Batch 0 should have only semantic queries (no crowns found)
        assert len(queries[0]) == num_classes
        assert queries[0].shape[1] == embedding_dim

        assert len(queries[1]) == num_classes + 1
        assert queries[1].shape[1] == embedding_dim

    def test_missing_class_to_id(self):
        with pytest.raises(ValueError):
            CrownTopQueryInitializer(
                input_channels=16,
                embedding_dim=32,
                num_classes=3,
                class_to_id=None,
                target_classes=["crown"],
                grid_size=0.2,
                min_distance_crown_tops=1,
                min_points_crown_detection=1,
                min_tree_height=0.5,
                smooth_canopy_height_model=False,
            )

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_missing_semantic_labels(self, device: str):
        input_channels = 16
        class_to_id = {"stem": 0, "crown": 1}

        query_initializer = CrownTopQueryInitializer(
            input_channels=input_channels,
            embedding_dim=32,
            num_classes=3,
            class_to_id=class_to_id,
            target_classes=["crown"],
            grid_size=0.2,
            min_distance_crown_tops=1,
            min_points_crown_detection=1,
            min_tree_height=0.5,
            smooth_canopy_height_model=False,
        ).to(device)

        xyz = torch.rand((40, 3), device=device)
        backbone_features = torch.rand((40, input_channels), device=device)
        batch_indices = torch.zeros(40, dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([40], dtype=torch.long, device=device)

        with pytest.raises(ValueError):
            query_initializer(backbone_features, xyz, batch_indices, point_cloud_sizes, semantic_labels=None)
