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

    @pytest.mark.parametrize("num_stems", (0, 3))
    @pytest.mark.parametrize("num_classes", (0, 3))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initializer(
        self, num_stems: int, num_classes: int, device: str, mocker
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
            input_channels=input_channels, embedding_dim=embedding_dim, num_classes=num_classes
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
    @pytest.mark.parametrize("tree_x_preset", (None, "tls", "uls"))
    def test_stem_detection(  # pylint: disable=too-many-locals
        self,
        num_classes: int,
        device: str,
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

        query_initializer = TreeXQueryInitializer(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            tree_x_preset=tree_x_preset,
        ).to(device=device)

        queries, selected_indices_list = query_initializer(
            backbone_features, input_xyz, downsampled_xyz, input_point_cloud_sizes, point_cloud_sizes
        )

        assert len(queries) == batch_size
        assert len(selected_indices_list) == batch_size
        for query in queries:
            assert query.shape == (num_stems + num_classes, embedding_dim)
        for selected_indices in selected_indices_list:
            assert len(selected_indices) == num_stems

    @pytest.mark.parametrize("num_classes", (0, 3))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    @pytest.mark.parametrize("tree_x_preset", (None, "tls", "uls"))
    def test_no_stems(  # pylint: disable=too-many-locals
        self, num_classes: int, device: str, tree_x_preset: Optional[Literal["tls", "uls"]]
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

        input_point_cloud_sizes = torch.tensor([len(input_xyz)], device=device)
        input_batch_sizes = torch.zeros(len(input_xyz), dtype=torch.long, device=device)

        downsampled_xyz, _, _, point_cloud_sizes, _ = voxel_downsampling(
            input_xyz, input_batch_sizes, input_point_cloud_sizes, voxel_size
        )
        backbone_features = torch.rand(len(downsampled_xyz), input_channels, device=device)

        query_initializer = TreeXQueryInitializer(
            input_channels=input_channels,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            tree_x_preset=tree_x_preset,
        ).to(device=device)

        queries, selected_indices_list = query_initializer(
            backbone_features, input_xyz, downsampled_xyz, input_point_cloud_sizes, point_cloud_sizes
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
