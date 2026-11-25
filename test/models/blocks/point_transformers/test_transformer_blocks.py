import gc

from pointtorch.config import flash_attention_is_available
import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers import Block, BlockSequence, SerializedBlock
from pointtorch_dev.models.blocks.point_transformers.utils import (
    get_relative_positions,
    get_padding_and_inverse,
    serialize_point_cloud,
    sparsify_point_cloud,
)


class TestBlock:
    """Tests for pointtorch_dev.models.blocks.point_transformers.Block."""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_v1(self, device: str):
        num_points = 128
        feature_dim = 32
        num_neighbors = 16
        groups = 8

        coords = torch.randn((num_points, 3), device=device)
        features = torch.randn((num_points, feature_dim), device=device)
        neighbor_indices = torch.randint(
            0,
            num_points - 1,
            (num_points, num_neighbors),
            device=device,
            dtype=torch.long,
        )

        block = Block(feature_dim, groups, use_attention_v2=False).to(device)

        out_features = block(coords, features, neighbor_indices)

        assert features.shape == out_features.shape

    @pytest.mark.parametrize("value_bias", [True, False])
    @pytest.mark.parametrize("pos_encoding_multiplier", [True, False])
    @pytest.mark.parametrize("pos_encoding_bias", [True, False])
    @pytest.mark.parametrize("enable_checkpointing", [True, False])
    @pytest.mark.parametrize("use_grouped_linear", [True, False])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_v2(
        self,
        value_bias: bool,
        pos_encoding_multiplier: bool,
        pos_encoding_bias: bool,
        enable_checkpointing: bool,
        use_grouped_linear: bool,
        device: str,
    ):
        num_points = 128
        feature_dim = 32
        num_neighbors = 16
        groups = 8

        coords = torch.randn((num_points, 3), device=device)
        features = torch.randn((num_points, feature_dim), device=device)
        neighbor_indices = torch.randint(
            0,
            num_points - 1,
            (num_points, num_neighbors),
            device=device,
            dtype=torch.long,
        )

        block = Block(
            feature_dim,
            groups,
            use_attention_v2=True,
            value_bias=value_bias,
            pos_encoding_multiplier=pos_encoding_multiplier,
            pos_encoding_bias=pos_encoding_bias,
            enable_checkpointing=enable_checkpointing,
            use_grouped_linear=use_grouped_linear,
        ).to(device)

        out_features = block(coords, features, neighbor_indices)

        assert features.shape == out_features.shape


class TestSerializedBlock:
    """Tests for pointtorch_dev.models.blocks.point_transformers.SerializedBlock."""

    @pytest.mark.parametrize("pre_norm", [True, False])
    @pytest.mark.parametrize("use_flash_attention", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, pre_norm: bool, use_flash_attention: bool, device: str):
        if use_flash_attention and (not flash_attention_is_available() or device == "cpu"):
            # Skip tests for flash attention if cuda is not available
            pytest.skip()

        batch_size = 2
        neighborhood_size = 128
        grid_size = 0.01
        feature_dim = 32
        num_heads = 2
        patch_size = 16
        orders = ("z", "z-trans")

        gc.collect()
        torch.cuda.empty_cache()

        point_count = batch_size * neighborhood_size
        coords = torch.randn((point_count, 3), device=device)
        features = torch.randn((point_count, feature_dim), device=device)

        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
        grid_coords = torch.div(coords - coords.min(0)[0], grid_size, rounding_mode="trunc").int()
        _, sparse_conv_points = sparsify_point_cloud(features, batch_indices, grid_coords)
        (
            _,
            _,
            serialization_order,
            serialization_inverse,
        ) = serialize_point_cloud(batch_indices, point_cloud_sizes, grid_coords, orders)
        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size,
            point_cloud_sizes,
            pad_small_point_clouds=use_flash_attention,
        )
        if use_flash_attention:
            relative_positions = None
        else:
            relative_positions = [
                get_relative_positions(patch_size, grid_coords, serialization_order[i][padding_indices])
                for i in range(len(orders))
            ]

        block = SerializedBlock(
            feature_dim,
            num_heads,
            patch_size=patch_size,
            enable_flash=use_flash_attention,
            enable_rpe=not use_flash_attention,
            pre_norm=pre_norm,
            upcast_attention=not use_flash_attention,
            upcast_softmax=not use_flash_attention,
        ).to(device)

        out_features = block(
            features,
            sparse_conv_points,
            serialization_order,
            serialization_inverse,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        )

        assert features.shape == out_features.shape

    @pytest.mark.parametrize("use_flash_attention", [True, False])
    def test_checkpointing(self, use_flash_attention: bool):
        if not torch.cuda.is_available():
            pytest.skip()  # spconv backward only works for CUDA
        if use_flash_attention and not flash_attention_is_available():
            pytest.skip()

        device = "cuda"
        batch_size = 2
        neighborhood_size = 128
        grid_size = 0.01
        feature_dim = 32
        num_heads = 2
        patch_size = 16
        orders = ("z", "z-trans")

        gc.collect()
        torch.cuda.empty_cache()

        point_count = batch_size * neighborhood_size
        coords = torch.randn((point_count, 3), device=device)
        features = torch.randn((point_count, feature_dim), device=device)

        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
        grid_coords = torch.div(coords - coords.min(0)[0], grid_size, rounding_mode="trunc").int()
        _, sparse_conv_points = sparsify_point_cloud(features, batch_indices, grid_coords)
        (
            _,
            _,
            serialization_order,
            serialization_inverse,
        ) = serialize_point_cloud(batch_indices, point_cloud_sizes, grid_coords, orders)

        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size,
            point_cloud_sizes,
            pad_small_point_clouds=use_flash_attention,
        )

        outputs = []
        gradients = []
        norm_running_means = []
        reference_state_dict = None
        for enable_checkpointing in [False, True]:
            block = SerializedBlock(
                feature_dim,
                num_heads,
                patch_size=patch_size,
                enable_flash=use_flash_attention,
                enable_rpe=False,
                norm_layer=torch.nn.BatchNorm1d,
                enable_checkpointing=enable_checkpointing,
            ).to(device)
            if reference_state_dict is None:
                reference_state_dict = {key: value.clone() for key, value in block.state_dict().items()}
            else:
                block.load_state_dict(reference_state_dict)
            block.train()

            input_features = features.clone().requires_grad_(True)
            out_features = block(
                input_features,
                sparse_conv_points,
                serialization_order,
                serialization_inverse,
                padding_indices,
                unpadding_indices,
                patch_offsets,
            )
            out_features.sum().backward()

            outputs.append(out_features.detach())
            gradients.append(
                [input_features.grad]
                + [parameter.grad for parameter in block.parameters() if parameter.grad is not None]
            )
            norm_running_means.append([block.norm1.running_mean.clone(), block.norm2.running_mean.clone()])

        tolerance = 1e-2 if use_flash_attention else 1e-5
        torch.testing.assert_close(outputs[0], outputs[1], atol=tolerance, rtol=tolerance)
        assert len(gradients[0]) == len(gradients[1])
        for gradient, checkpointed_gradient in zip(gradients[0], gradients[1]):
            torch.testing.assert_close(gradient, checkpointed_gradient, atol=tolerance, rtol=tolerance)
        # batch normalization statistics must not be updated twice when checkpointing is enabled
        for running_mean, checkpointed_running_mean in zip(norm_running_means[0], norm_running_means[1]):
            torch.testing.assert_close(running_mean, checkpointed_running_mean)


class TestBlockSequence:
    """Tests BlockSequence of TransformerV2 architecture."""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_v1(self, device: str):

        num_layers = 2
        batch_size = 2
        neighborhood_size = 128
        feature_dim = 32
        groups = 8

        coords = torch.randn((batch_size * neighborhood_size, 3), device=device)
        features = torch.randn((coords.shape[0], feature_dim), device=device)
        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)

        block_sequence = BlockSequence(num_layers, feature_dim, groups, use_attention_v2=False).to(device)

        out_features = block_sequence(coords, features, batch_indices, point_cloud_sizes)

        assert features.size() == out_features.size()

    @pytest.mark.parametrize("value_bias", [True, False])
    @pytest.mark.parametrize("pos_encoding_multiplier", [True, False])
    @pytest.mark.parametrize("pos_encoding_bias", [True, False])
    @pytest.mark.parametrize("enable_checkpointing", [True, False])
    @pytest.mark.parametrize("use_grouped_linear", [True, False])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_v2(
        self,
        value_bias: bool,
        pos_encoding_multiplier: bool,
        pos_encoding_bias: bool,
        enable_checkpointing: bool,
        use_grouped_linear: bool,
        device: str,
    ):
        num_layers = 2
        batch_size = 2
        neighborhood_size = 128
        feature_dim = 32
        groups = 8

        coords = torch.randn((batch_size * neighborhood_size, 3), device=device)
        features = torch.randn((coords.shape[0], feature_dim), device=device)
        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)

        block_sequence = BlockSequence(
            num_layers,
            feature_dim,
            groups,
            use_attention_v2=True,
            value_bias=value_bias,
            pos_encoding_multiplier=pos_encoding_multiplier,
            pos_encoding_bias=pos_encoding_bias,
            enable_checkpointing=enable_checkpointing,
            use_grouped_linear=use_grouped_linear,
        ).to(device)

        out_features = block_sequence(coords, features, batch_indices, point_cloud_sizes)

        assert features.size() == out_features.size()

    def test_invalid_configuration(self):
        with pytest.raises(ValueError):
            BlockSequence(num_layers=2, feature_dim=32, groups=8, p_drop_path=(0.2, 0.3, 0.4))
