""" Tests for the pointtorch.models.UNet class and its submodules. """

import functools

import pytest
import torch

from pointtorch.losses.semantic_segmentation import CrossEntropyLoss
from pointtorch.models import UNet
from pointtorch.models.u_net import PointBasedMLP


class TestUNet:
    """Tests for the pointtorch.models.UNet class."""

    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else [])
    def test_overfitting(self, device: str):  # pylint: disable=too-many-locals

        print("########## Overfitting tests for U-Net ##########")
        input_dim = 3
        num_classes = 4
        encoder_channels = 32
        norm_fn = functools.partial(torch.nn.BatchNorm1d, eps=1e-4, momentum=0.1)
        segmentation_head = PointBasedMLP(encoder_channels, num_classes, norm_fn=norm_fn)
        u_net = UNet(input_dim, segmentation_head).to(device)

        criterion = CrossEntropyLoss().to(device)
        optimizer = torch.optim.Adam(u_net.parameters(), lr=0.001)

        batch_size = 150
        training_coords = torch.randn(batch_size, 3, device=device)
        labels = torch.randint(0, num_classes - 1, [batch_size], dtype=torch.long, device=device)

        batch_indices = torch.tensor([0] * (batch_size // 2) + [1] * (batch_size // 2), dtype=torch.long, device=device)
        neighborhood_sizes = torch.tensor([batch_size // 2, batch_size // 2], dtype=torch.long, device=device)

        start_accuracy = 0.0

        for epoch in range(10):
            predictions = u_net(training_coords, batch_indices, point_cloud_sizes=neighborhood_sizes)
            predictions = predictions.reshape(-1, num_classes)

            loss = criterion(predictions, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sharp_predictions = torch.argmax(predictions, dim=-1)

            accuracy = (labels == sharp_predictions).sum().float() / len(labels)

            print(f"Accuracy: {accuracy.item():.2f}")

            if epoch == 0:
                start_accuracy = accuracy.item()

            if accuracy > 0.65:
                break

        assert accuracy >= min(start_accuracy + 0.4, 0.65)
        assert accuracy >= 1 / num_classes
