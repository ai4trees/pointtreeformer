"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.TreeXQueryInitializer"""

from typing import Literal, Optional

import numpy as np
from pointtorch.operations.torch import voxel_downsampling
import pytest
import torch

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import TreeXQueryInitializer
from test.models._generate_data import (  # pylint: disable=wrong-import-order
    generate_circle_points,
    generate_grid_points,
)


class TestTreeXInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.TreeXQueryInitializer"""

    @pytest.mark.parametrize("include_stem_data_in_query", (True, False))
    @pytest.mark.parametrize("num_stems", (0, 3))
    @pytest.mark.parametrize("num_classes", (0, 3))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initializer(
        self, include_stem_data_in_query: bool, num_stems: int, num_classes: int, device: str, mocker
    ):  # pylint: disable=too-many-locals
        embedding_dim = 32
        input_channels = 16

        backbone_features = torch.rand(20, input_channels, device=device)
        input_xyz = torch.rand(40, 3, device=device)
        tile_xyz = torch.split(input_xyz, 10)
        downsampled_xyz = torch.cat([part[:5] for part in tile_xyz])

        point_cloud_sizes = torch.tensor([5, 5, 5, 5], device=device)
        input_point_cloud_sizes = torch.tensor([10, 10, 10, 10], device=device)

        dummy_stem_positions = np.random.rand(num_stems, 2)
        dummy_stem_diameters = np.random.rand(num_stems) + 1.0
        dummy_terrain_heights_at_stems = np.random.rand(num_stems) * 0.5

        mocker.patch.object(
            TreeXQueryInitializer,
            "_run_tree_x_stem_detection",
            return_value=(dummy_stem_positions, dummy_stem_diameters, dummy_terrain_heights_at_stems),
        )
        query_initializer = TreeXQueryInitializer(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            include_stem_data_in_query=include_stem_data_in_query,
        ).to(device=device)

        queries, selected_indices_list = query_initializer(
            backbone_features, input_xyz, downsampled_xyz, input_point_cloud_sizes, point_cloud_sizes
        )
        print(len(queries))
        assert len(queries) == 4
        assert len(selected_indices_list) == 4
        for query in queries:
            assert query.shape == (num_stems + num_classes, embedding_dim)
        for selected_indices in selected_indices_list:
            assert selected_indices.shape == (num_stems,)

    @pytest.mark.parametrize("num_classes", (0, 3))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    @pytest.mark.parametrize("use_target_labels", (True, False))
    @pytest.mark.parametrize(
        "use_terrain_labels, provide_terrain_points", ((True, True), (True, False), (False, False))
    )
    @pytest.mark.parametrize("tree_x_preset", (None, "tls", "uls"))
    def test_stem_detection(  # pylint: disable=too-many-locals
        self,
        num_classes: int,
        device: str,
        use_target_labels: bool,
        use_terrain_labels: bool,
        provide_terrain_points: bool,
        tree_x_preset: Optional[Literal["tls", "uls"]],
    ):
        seed = 0
        torch_random_generator = torch.Generator(device=device)
        torch_random_generator.manual_seed(seed)

        embedding_dim = 32
        input_channels = 16
        batch_size = 2
        voxel_size = 0.1
        num_stems = 2
        num_points_per_stem = 5000 if tree_x_preset == "uls" else 40000

        # generate dummy stems
        input_xy = generate_circle_points(
            np.array([[0, 0, 0.3], [10, 0, 0.5]]),
            min_points=num_points_per_stem,
            max_points=num_points_per_stem,
            variance=0.04 if tree_x_preset == "uls" else 0.01,
            seed=seed,
        )
        input_xyz = torch.column_stack(
            (
                torch.from_numpy(input_xy).to(device),
                torch.rand(len(input_xy), device=device, generator=torch_random_generator).reshape(-1, 1) * 5,
            )
        )
        input_xyz = torch.concatenate((input_xyz, input_xyz))

        input_point_cloud_sizes = torch.tensor(
            [num_points_per_stem * num_stems, num_points_per_stem * num_stems], device=device
        )
        input_batch_sizes = torch.zeros(len(input_xyz), dtype=torch.long, device=device)
        input_batch_sizes[num_points_per_stem * num_stems :] = 1

        downsampled_xyz, _, _, point_cloud_sizes, _ = voxel_downsampling(
            input_xyz, input_batch_sizes, input_point_cloud_sizes, voxel_size
        )
        backbone_features = torch.rand(
            len(downsampled_xyz), input_channels, device=device, generator=torch_random_generator
        )

        semantic_labels = None
        class_to_id = {"terrain": 0, "stem": 1, "crown": 2} if use_target_labels or use_terrain_labels else None
        target_classes = None
        terrain_classes = None

        if use_target_labels:
            target_classes = ["stem"]
            semantic_labels = torch.tensor(
                [1] * num_points_per_stem + [2] * num_points_per_stem, dtype=torch.long, device=device
            )
            semantic_labels = torch.concatenate((semantic_labels, semantic_labels))
            # one stem is masked out by semantic labels
            num_stems = 1
        if use_terrain_labels:
            terrain_classes = ["terrain"]
            if semantic_labels is None:
                semantic_labels = torch.ones(len(input_xyz), dtype=torch.long, device=device)
            if provide_terrain_points:
                height_mask = input_xyz[:, 2] <= torch.quantile(input_xyz[:, 2], 0.1)
                semantic_labels[height_mask] = 0

        query_initializer = TreeXQueryInitializer(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            tree_x_preset=tree_x_preset,
            class_to_id=class_to_id,
            target_classes=target_classes,
            terrain_classes=terrain_classes,
        ).to(device=device)

        queries, selected_indices_list = query_initializer(
            backbone_features,
            input_xyz,
            downsampled_xyz,
            input_point_cloud_sizes,
            point_cloud_sizes,
            semantic_labels=semantic_labels,
        )

        assert len(queries) == batch_size
        assert len(selected_indices_list) == batch_size
        for query in queries:
            assert query.shape == (num_stems + num_classes, embedding_dim)
        for selected_indices in selected_indices_list:
            assert len(selected_indices) == num_stems

    @pytest.mark.parametrize("num_classes", (0, 3))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    @pytest.mark.parametrize(
        "random_points_in_stem_layer, use_semantic_labels", ((True, False), (False, False), (False, True))
    )
    @pytest.mark.parametrize("tree_x_preset", (None, "tls", "uls"))
    def test_no_stems(  # pylint: disable=too-many-locals
        self,
        num_classes: int,
        device: str,
        random_points_in_stem_layer: bool,
        use_semantic_labels: bool,
        tree_x_preset: Optional[Literal["tls", "uls"]],
    ):
        embedding_dim = 32
        input_channels = 16
        batch_size = 1
        voxel_size = 0.1

        # generate ground plane without any stems
        input_xy = generate_grid_points((100, 100), 0.1)
        input_xyz = torch.column_stack(
            (torch.from_numpy(input_xy).to(device), torch.zeros(len(input_xy), device=device).reshape(-1, 1))
        )
        if random_points_in_stem_layer:
            # add some random points so that stem layer is not empty
            noise_points = torch.rand((100, 3), dtype=torch.float, device=device)
            noise_points[:, :2] = noise_points[:, :2] * 10
            noise_points[:, 2] = noise_points[:, 2] + 2
            input_xyz = torch.cat((input_xyz, noise_points))

        input_point_cloud_sizes = torch.tensor([len(input_xyz)], device=device)
        input_batch_sizes = torch.zeros(len(input_xyz), dtype=torch.long, device=device)

        downsampled_xyz, _, _, point_cloud_sizes, _ = voxel_downsampling(
            input_xyz, input_batch_sizes, input_point_cloud_sizes, voxel_size
        )
        backbone_features = torch.rand(len(downsampled_xyz), input_channels, device=device)

        semantic_labels = None
        class_to_id = None
        target_classes = None

        if use_semantic_labels:
            class_to_id = {"non-stem": 0, "stem": 1}
            target_classes = ["stem"]
            semantic_labels = torch.zeros(len(input_xyz), dtype=torch.long, device=device)

        query_initializer = TreeXQueryInitializer(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            tree_x_preset=tree_x_preset,
            class_to_id=class_to_id,
            target_classes=target_classes,
        ).to(device=device)

        queries, selected_indices_list = query_initializer(
            backbone_features,
            input_xyz,
            downsampled_xyz,
            input_point_cloud_sizes,
            point_cloud_sizes,
            semantic_labels=semantic_labels,
        )

        assert len(queries) == batch_size
        assert len(selected_indices_list) == batch_size
        assert queries[0].shape == (num_classes, embedding_dim)
        assert len(selected_indices_list[0]) == 0

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_stem_matching(self, device: str):
        coords = torch.tensor([-1.0, 0.0, 1.0], device=device)
        x, y, z = torch.meshgrid(coords, coords, coords, indexing="ij")

        voxel_xyz = torch.stack((x.flatten(), y.flatten(), z.flatten()), dim=1)

        stem_xyz = torch.tensor([[0.1, -0.2, 1.2], [0.2, -0.6, 0.8], [-1.0, 0.2, 0.1]], device=device)

        indices = TreeXQueryInitializer._match_stems_to_voxels(stem_xyz, voxel_xyz)  # pylint: disable=protected-access

        np.testing.assert_array_equal(voxel_xyz[indices][0].cpu().numpy(), np.array([0, 0, 1], dtype=np.int64))
        np.testing.assert_array_equal(voxel_xyz[indices][1].cpu().numpy(), np.array([0, -1, 1], dtype=np.int64))
        np.testing.assert_array_equal(voxel_xyz[indices][2].cpu().numpy(), np.array([-1, 0, 0], dtype=np.int64))

    def test_invalid_preset(self):
        with pytest.raises(ValueError):
            TreeXQueryInitializer(
                input_channels=16,
                embedding_dim=32,
                num_classes=2,
                tree_x_preset="invalid",
            )

    @pytest.mark.parametrize("provide_target_classes, provide_terrain_classes", ((True, False), (False, True)))
    def test_missing_class_to_id(self, provide_target_classes: bool, provide_terrain_classes: bool):
        with pytest.raises(ValueError):
            TreeXQueryInitializer(
                input_channels=16,
                embedding_dim=32,
                num_classes=2,
                target_classes=["stem"] if provide_target_classes else None,
                terrain_classes=["terrain"] if provide_terrain_classes else None,
            )

    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_missing_semantic_labels_for_target_classes(self, device: str):
        input_channels = 16

        query_initializer = TreeXQueryInitializer(
            input_channels=16,
            embedding_dim=32,
            num_classes=2,
            class_to_id={"non-stem": 0, "stem": 1},
            target_classes=["stem"],
        ).to(device=device)

        backbone_features = torch.rand(4, input_channels, device=device)
        input_xyz = torch.rand(4, 3, device=device)
        downsampled_xyz = torch.rand(4, 3, device=device)
        input_point_cloud_sizes = torch.tensor([4], device=device)
        point_cloud_sizes = torch.tensor([4], device=device)

        with pytest.raises(ValueError):
            query_initializer(
                backbone_features,
                input_xyz,
                downsampled_xyz,
                input_point_cloud_sizes,
                point_cloud_sizes,
            )
