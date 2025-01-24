""" Tests for pointtorch.operations.torch.region_growing. """

import numpy
import pytest
import torch

from pointtorch_dev.operations.torch import region_growing


class TestRegionGrowing:
    """Tests for pointtorch.operations.torch.region_growing."""

    def test_region_growing(self):
        coords = torch.tensor(
            [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [2.0, 2.0, 2.0], [0.4, 0.4, 0.4], [2.5, 2.5, 2.5], [2.6, 2.6, 2.6]]
        )
        labels = torch.tensor([1, 1, 1, 2, 2, 2])
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1])

        clusters = region_growing(coords, batch_indices, labels=labels, k=4, radius=1, min_cluster_size=2)

        expected_clusters = [torch.tensor([0, 1]), torch.tensor([4, 5])]
        assert len(clusters) == len(expected_clusters)
        for cluster, expected in zip(clusters, expected_clusters):
            numpy.testing.assert_array_equal(expected, cluster)

    def test_ignore_labels(self):
        coords = torch.tensor(
            [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3], [2.4, 2.4, 2.4], [2.5, 2.5, 2.5], [2.6, 2.6, 2.6]]
        )
        labels = torch.tensor([1, 1, 3, 4, 2, 2])
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 1])

        clusters = region_growing(
            coords, batch_indices, labels=labels, k=4, radius=1, min_cluster_size=2, ignore_labels=[3, 4]
        )

        expected_clusters = [torch.tensor([0, 1]), torch.tensor([4, 5])]
        assert len(clusters) == len(expected_clusters)
        for cluster, expected in zip(clusters, expected_clusters):
            numpy.testing.assert_array_equal(expected, cluster)

    def test_invalid_input_shapes(self):
        num_points = 4
        coords = torch.randn((num_points, 3), dtype=torch.float)
        labels = torch.zeros(num_points + 1, dtype=torch.long)
        batch_indices = torch.zeros(num_points, dtype=torch.long)

        with pytest.raises(ValueError):
            region_growing(coords, batch_indices, labels=labels)
