"""Tests for pointtorch.models.blocks.BatchNorm."""

import numpy as np
import pytest
import torch

from pointtorch_dev.models.blocks import BatchNorm


class TestBatchNorm:
    """Tests for pointtorch.models.blocks.BatchNorm."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self):
        return {
            "feature_dim": 32,
            "num_input_points": 10,
            "use_batch_normalization": True,
        }

    @pytest.mark.parametrize("use_batch_normalization", [True, False])
    @pytest.mark.parametrize("input_dims", [2, 3, 4])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, use_batch_normalization: bool, input_dims: int, device: str, setup):

        batchnorm_block = BatchNorm(setup["feature_dim"], use_batch_normalization).to(device)
        assert isinstance(str(batchnorm_block), str)

        if input_dims == 2:
            features = torch.randn((setup["num_input_points"], 32), device=device)
        elif input_dims == 3:
            features = torch.randn((setup["num_input_points"], 16, 32), device=device)
        else:
            if use_batch_normalization:
                with pytest.raises(ValueError):
                    batchnorm_block = BatchNorm(setup["feature_dim"], use_batch_normalization).to(device)
                    features = torch.randn((setup["num_input_points"], 16, 16, 32), device=device)
                    output_features = batchnorm_block(features)
                return
            features = torch.randn((setup["num_input_points"], 16, 16, 32), device=device)

        output_features = batchnorm_block(features)

        assert features.size() == output_features.size()

    @pytest.mark.parametrize("input_dims", [2, 3])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_tracking_of_running_stats(self, input_dims: int, device: str, setup):  # pylint: disable=too-many-locals
        """
        Tests that, with :code:`track_running_stats = True`, the batch normalization block tracks running mean and
        variance during training and uses these values for batch normalization during inference.
        """

        batchnorm_block = BatchNorm(
            setup["feature_dim"],
            setup["use_batch_normalization"],
            momentum=1,
            track_running_stats=True,
        ).to(device)

        weight = batchnorm_block.batch_norm.weight.detach().cpu().numpy()  # pylint: disable=not-callable
        bias = batchnorm_block.batch_norm.bias.detach().cpu().numpy()  # pylint: disable=not-callable
        eps = batchnorm_block.batch_norm.eps

        # test that during training the running mean and variance are tracked
        if input_dims == 2:
            normalization_dims = 0
            train_features = torch.ones(
                (setup["num_input_points"], setup["feature_dim"]),
                device=device,
            )
            train_features[:5] *= 3
            test_features = torch.zeros(
                setup["num_input_points"],
                setup["feature_dim"],
                device=device,
            )
        else:
            normalization_dims = (0, 1)
            num_neighbors = 16
            train_features = torch.ones(
                (setup["num_input_points"], num_neighbors, setup["feature_dim"]),
                device=device,
            )
            train_features[:5, :] *= 3
            test_features = torch.zeros(
                setup["num_input_points"],
                num_neighbors,
                setup["feature_dim"],
                device=device,
            )

        assert batchnorm_block.batch_norm.running_mean is not None
        assert batchnorm_block.batch_norm.running_var is not None

        batchnorm_block.train()
        normalized_train_features = batchnorm_block(train_features).detach().cpu()

        expected_running_mean = np.ones(setup["feature_dim"], dtype=np.float32) * 2
        expected_running_var = torch.var(train_features, dim=normalization_dims).float().cpu().numpy()

        running_mean = batchnorm_block.batch_norm.running_mean.cpu().numpy()
        running_var = batchnorm_block.batch_norm.running_var.cpu().numpy()

        np.testing.assert_almost_equal(expected_running_mean, running_mean)
        np.testing.assert_almost_equal(expected_running_var, running_var)

        # test that the statistics of the current batch are used for normalization during training
        np.testing.assert_almost_equal(
            np.zeros(setup["feature_dim"]) * weight + bias,
            normalized_train_features.mean(dim=normalization_dims).cpu(),
        )

        # test that the mean and variance estimated from the training data are used for batch normalization during
        # inference
        batchnorm_block.eval()
        normalized_test_features = batchnorm_block(test_features).detach().cpu().numpy()

        expected_normalized_test_features = test_features.cpu().numpy() - running_mean
        expected_normalized_test_features /= np.sqrt(running_var + eps) * weight + bias

        np.testing.assert_array_equal(expected_normalized_test_features, normalized_test_features)

    @pytest.mark.parametrize("input_dims", [2, 3])
    def test_tracking_of_running_stats_disabled(self, input_dims: int, setup):
        """
        Tests that, with :code:`track_running_stats = False`, the batch normalization block uses the statistics of the
        current batch for normalization during both training and inference.
        """

        batchnorm_block = BatchNorm(
            setup["feature_dim"],
            setup["use_batch_normalization"],
            momentum=1,
            track_running_stats=False,
        )
        weight = batchnorm_block.batch_norm.weight.detach().cpu().numpy()  # pylint: disable=not-callable
        bias = batchnorm_block.batch_norm.bias.detach().cpu().numpy()  # pylint: disable=not-callable

        assert batchnorm_block.batch_norm.running_mean is None
        assert batchnorm_block.batch_norm.running_var is None

        batchnorm_block.train()
        if input_dims == 2:
            normalization_dims = 0
            train_features = torch.ones((setup["num_input_points"], setup["feature_dim"]))
        else:
            normalization_dims = (0, 1)
            num_neighbors = 16
            train_features = torch.ones((setup["num_input_points"], num_neighbors, setup["feature_dim"]))

        normalized_train_features = batchnorm_block(train_features).detach().cpu()

        np.testing.assert_array_equal(
            np.zeros(setup["feature_dim"]) * weight + bias,
            normalized_train_features.mean(dim=normalization_dims).numpy(),
        )

        batchnorm_block.eval()
        test_features = train_features * 2
        normalized_test_features = batchnorm_block(test_features).detach().cpu()

        np.testing.assert_array_equal(
            np.zeros(setup["feature_dim"]) * weight + bias,
            normalized_test_features.mean(dim=normalization_dims).numpy(),
        )
