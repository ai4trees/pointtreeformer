"""Tests for pointtorch.models.PointTransformerV3."""

import gc

from pointtorch.config import flash_attention_is_available
import pytest
import torch

from pointtorch_dev.models.backbones import PointTransformerV3
from pointtorch_dev.models.blocks import PointMLP
from pointtorch_dev.losses.semantic_segmentation import CrossEntropyLoss


class TestPointTransformerV3:
    """Tests for pointtorch.models.PointTransformerV3."""

    @pytest.fixture(autouse=True, scope="class")
    def model_settings(self):
        return {
            "batch_size": 2,
            "neighborhood_size": 128,
            "grid_size": 0.01,
            "num_classes": 3,
            "input_dim": 4,
        }

    @pytest.mark.parametrize("use_flash_attention", [True, False])
    @pytest.mark.parametrize("enable_checkpointing", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, use_flash_attention: bool, enable_checkpointing: bool, model_settings, device: torch.device):
        """Tests the forward method."""
        gc.collect()
        torch.cuda.empty_cache()

        if use_flash_attention and (not flash_attention_is_available() or device == "cpu"):
            # Skip tests for flash attention if cuda is not available
            pytest.skip()

        input_batch = torch.randn(
            (
                model_settings["batch_size"] * model_settings["neighborhood_size"],
                model_settings["input_dim"],
            ),
            device=device,
        )

        batch_indices = torch.arange(model_settings["batch_size"], device=input_batch.device, dtype=torch.long)
        batch_indices = (
            batch_indices.unsqueeze(-1)
            .expand(model_settings["batch_size"], model_settings["neighborhood_size"])
            .flatten()
        )
        decoder_output_dim = 64
        transformer = PointTransformerV3(
            model_settings["input_dim"],
            encoder_channels=(32, decoder_output_dim, 128, 256, 512),
            encoder_patch_sizes=48,
            decoder_patch_sizes=48,
            grid_size=model_settings["grid_size"],
            enable_flash_attention=use_flash_attention,
            enable_rpe=not use_flash_attention,
            upcast_attention=not use_flash_attention,
            upcast_softmax=not use_flash_attention,
            enable_checkpointing=enable_checkpointing,
        ).to(device)
        assert transformer.output_channels() == decoder_output_dim
        prediction = transformer(input_batch, batch_indices)
        assert (
            torch.Size(
                (
                    model_settings["batch_size"] * model_settings["neighborhood_size"],
                    decoder_output_dim,
                )
            )
            == prediction.size()
        )

        gc.collect()
        torch.cuda.empty_cache()

    @pytest.mark.parametrize("use_flash_attention", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else [])
    def test_overfitting(  # pylint: disable=too-many-locals
        self, use_flash_attention: bool, device: torch.device, model_settings
    ):
        if use_flash_attention and (not flash_attention_is_available() or device == "cpu"):
            # Skip tests for flash attention if flash attention is not installed
            pytest.skip()

        gc.collect()
        torch.cuda.empty_cache()

        print("########## Overfitting tests for PointTransformerV3 ##########")

        training_coords = torch.randn(
            model_settings["batch_size"] * model_settings["neighborhood_size"],
            model_settings["input_dim"],
            device=device,
        )
        labels = torch.randint(
            0,
            model_settings["num_classes"] - 1,
            [model_settings["batch_size"] * model_settings["neighborhood_size"]],
            dtype=torch.long,
            device=device,
        )

        batch_indices = torch.tensor(
            [0] * model_settings["neighborhood_size"] + [1] * model_settings["neighborhood_size"],
            dtype=torch.long,
            device=device,
        )
        neighborhood_sizes = torch.tensor(
            [model_settings["neighborhood_size"], model_settings["neighborhood_size"]],
            dtype=torch.long,
            device=device,
        )

        start_accuracy = 0
        decoder_output_dim = 64
        transformer = PointTransformerV3(
            model_settings["input_dim"],
            encoder_channels=(32, decoder_output_dim, 128, 256, 512),
            encoder_patch_sizes=(48, 48, 48, 48, 48),
            decoder_patch_sizes=(48, 48, 48, 48),
            grid_size=model_settings["grid_size"],
            enable_flash_attention=use_flash_attention,
            enable_rpe=not use_flash_attention,
            upcast_attention=not use_flash_attention,
            upcast_softmax=not use_flash_attention,
        ).to(device)

        criterion = CrossEntropyLoss().to(device)
        optimizer = torch.optim.Adam(transformer.parameters(), lr=0.001)
        segmentation_head = PointMLP(
            [decoder_output_dim, model_settings["num_classes"]],
            last_layer_with_activation=False,
        ).to(device)

        accuracy = 0
        for epoch in range(15):
            predictions = transformer(training_coords, batch_indices, point_cloud_sizes=neighborhood_sizes)
            predictions = segmentation_head(predictions)
            predictions = predictions.reshape(-1, model_settings["num_classes"])

            loss = criterion(predictions, labels)

            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            loss.backward()
            optimizer.step()

            sharp_predictions = torch.argmax(predictions, dim=-1)

            accuracy = (labels == sharp_predictions).sum().float() / len(labels)

            print(f"Accuracy: {accuracy.item():.2f}")

            if epoch == 0:
                start_accuracy = accuracy

            if accuracy > 0.80:
                break

        assert accuracy >= min(start_accuracy + 0.4, 0.80)
        assert accuracy >= 1 / model_settings["num_classes"]

        gc.collect()
        torch.cuda.empty_cache()

    def test_default_values(self):
        point_transformer_v3 = PointTransformerV3(input_columns=4, enable_flash_attention=False)
        assert isinstance(point_transformer_v3, PointTransformerV3)

    def test_invalid_strides(self):
        with pytest.raises(
            ValueError, match="The number of specified strides is not equal to the number of encoder layers."
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
            )

    def test_invalid_encoder_channels(self):
        with pytest.raises(
            ValueError, match="The number of specified encoder channels is not equal to the number of encoder layers."
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
            )

    def test_encoder_heads(self):
        with pytest.raises(
            ValueError,
            match="The number of specified encoder head numbers is not equal to the number of encoder layers.",
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
            )

    def test_invalid_encoder_patch_sizes(self):
        with pytest.raises(
            ValueError,
            match="The number of specified encoder patch sizes is not equal to the number of encoder layers.",
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
            )

    def test_invalid_decoder_layers(self):
        with pytest.raises(ValueError, match="The number of encoder and decoder layers must be the same."):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
            )

    def test_invalid_decoder_channels(self):
        with pytest.raises(
            ValueError, match="The number of specified decoder channels is not equal to the number of decoder layers."
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                decoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
            )

    def test_invalid_decoder_heads(self):
        with pytest.raises(
            ValueError,
            match="The number of specified decoder head numbers is not equal to the number of decoder layers.",
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4, 4),
            )

    def test_invalid_decoder_patch_sizes(self):
        with pytest.raises(
            ValueError,
            match="The number of specified decoder patch sizes is not equal to the number of decoder layers.",
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
            )

    def test_invalid_pd_norm_conditions(self):
        with pytest.raises(
            ValueError, match="PDNorm conditions have to be provided in order to use prompt-driven normalization."
        ):
            PointTransformerV3(
                input_columns=4,
                encoder_channels=(32, 64, 128, 256, 512),
                encoder_patch_sizes=(48, 48, 48, 48, 48),
                decoder_patch_sizes=(48, 48, 48, 48),
                grid_size=0.01,
                encoder_layers=(2, 2, 2, 2, 2),
                decoder_layers=(2, 2, 2, 2),
                strides=(1, 1, 1, 1),
                encoder_attn_heads=(4, 4, 4, 4, 4),
                decoder_attn_heads=(4, 4, 4, 4),
                enable_flash_attention=True,
                enable_rpe=False,
                upcast_attention=False,
                upcast_softmax=False,
                pdnorm_batch_norm=True,
                pdnorm_conditions=(),
            )
