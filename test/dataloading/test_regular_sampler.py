"""Tests for the pointtorch.dataloading.RegularSampler class."""

from typing import Optional

import numpy as np
import numpy.typing as npt
import pytest

from pointtorch_dev.dataloading import RegularSampler


class TestRegularSampler:
    """Tests for the pointtorch.dataloading.RegularSampler class."""

    @pytest.fixture(params=[1, 2, 3], ids=["1D", "2D", "3D"])
    def points(self, request) -> npt.NDArray:
        points = np.array(
            [
                [0, 0, 0],
                [0.25, 0, 0],
                [2, 0, 0],
                [2.25, 0, 0],
                [4, 0, 0],
                [4.25, 0, 0],
            ],
            dtype=np.float64,
        )
        return points[:, : request.param]

    def test_sampling_no_weights(self, points: npt.NDArray):
        num_samples = 1000

        sampler = RegularSampler(points, num_samples=num_samples, radius=0.5)
        sampled_indices = np.array(list(sampler))

        assert len(sampled_indices) == num_samples

        samples_0_1 = np.isin(sampled_indices, [0, 1]).sum()
        samples_2_3 = np.isin(sampled_indices, [2, 3]).sum()
        samples_4_5 = np.isin(sampled_indices, [4, 5]).sum()

        # the sampled points should be spaced regularly
        assert (samples_0_1 / num_samples) == pytest.approx(1 / 3, abs=0.01)
        assert (samples_2_3 / num_samples) == pytest.approx(1 / 3, abs=0.01)
        assert (samples_4_5 / num_samples) == pytest.approx(1 / 3, abs=0.01)

    @pytest.mark.parametrize("num_points, num_samples", [(100000, 1000), (10, 1000)])
    def test_sampling_with_weights(self, num_points: int, num_samples: int):
        points = np.zeros((num_points, 3), dtype=np.float64)
        points[:, 0] = np.arange(num_points, dtype=np.float64) * 2

        point_weights = np.ones(num_points, dtype=np.float64)
        point_weights[: int(num_points / 2)] = 2

        sampler = RegularSampler(
            points,
            num_samples=num_samples,
            radius=0.5,
            point_weights=point_weights,
            generator=np.random.default_rng(seed=42),
        )
        sampled_indices = np.array(list(sampler))

        assert len(sampled_indices) == num_samples

        samples_class_1 = (sampled_indices < int(num_points / 2)).sum()

        # the sampled points should be spaced regularly
        assert (samples_class_1 / num_samples) == pytest.approx(2 / 3, abs=0.01)

    def test_balance_regular_sampling_and_weights(self):
        points = np.array(
            [
                [-0.01, 0, 0],  # cluster 1
                [0, 0.01, 0],
                [0.01, 0, 0],
                [0, -0.01, 0],
                [20, 0, 0],  # cluster 2
                [40 - 0.01, 0, 0],  # cluster 3
                [40, 0.01, 0],
                [40.01, 0, 0],
                [40, -0.01, 0],
                [60, 0, 0],  # cluster 4
            ],
            dtype=np.float64,
        )
        class_labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
        class_weights = np.array([1, 2], dtype=np.float64)
        point_weights = class_weights[class_labels]

        sampler = RegularSampler(
            points,
            num_samples=10000,
            radius=2,
            generator=np.random.default_rng(seed=42),
            point_weights=point_weights,
        )
        sampled_indices = np.array(list(sampler))

        samples_cluster_1 = np.isin(sampled_indices, [0, 1, 2, 3]).sum()
        samples_cluster_2 = (sampled_indices == 4).sum()

        samples_cluster_3 = np.isin(sampled_indices, [5, 6, 7, 8]).sum()
        samples_cluster_4 = (sampled_indices == 9).sum()

        # regular sampling should produce a similar number of samples from all clusters belonging to the same class
        assert 0.5 == pytest.approx(samples_cluster_1 / (samples_cluster_1 + samples_cluster_2), abs=0.03)
        assert 0.5 == pytest.approx(samples_cluster_3 / (samples_cluster_3 + samples_cluster_4), abs=0.03)

        # class 1 should be oversampled according to the class weights
        assert 0.5 == pytest.approx(
            (samples_cluster_1 + samples_cluster_2) / (samples_cluster_3 + samples_cluster_4), abs=0.03
        )

    def test_sampling_with_weights_and_missing_classes(self):
        points = np.array([[0, 0, 0], [5, 5, 0]], dtype=np.float64)
        class_labels = np.array([1, 1], dtype=np.int64)
        class_weights = np.array([10, 1], dtype=np.float64)
        point_weights = class_weights[class_labels]

        sampler = RegularSampler(
            points,
            num_samples=1000,
            radius=0.5,
            point_weights=point_weights,
        )
        sampled_indices = list(sampler)

        percentage_point_1 = sampled_indices.count(0) / len(sampled_indices)
        percentage_point_2 = sampled_indices.count(1) / len(sampled_indices)

        # If we wouldn't internally set the probability of sampling an absent class to zero, because of its high weight,
        # class 0 would be drawn quite often yet has no point in this dataset. Due to the subsequent usage of an array
        # full of np.inf values, the np.argmin operation would always yield the point with index 0 irrespective of its
        # current potential. Ignoring class 0 allows to only sample a class with corresponding points, where now the
        # potential differences do matter again.
        assert 0.5 == pytest.approx(percentage_point_1, abs=0.03)
        assert 0.5 == pytest.approx(percentage_point_2, abs=0.03)

    @pytest.mark.parametrize("dim", [2, 3])
    def test_dim(self, points: npt.NDArray, dim: int):
        points = np.array([[0, 0, 0], [0.1, 0.1, 10], [10, 0, 0]], dtype=np.float64)

        sampler = RegularSampler(points, num_samples=1000, radius=0.5, dim=dim)
        sampled_indices = list(sampler)

        percentage_point_3 = sampled_indices.count(2) / len(sampled_indices)

        # points 1 and 2 form a cluster only if dim=2 and are too far away from each other with dim=3
        expected_sample_percentage = 0.33 if dim == 3 else 0.5
        assert expected_sample_percentage == pytest.approx(percentage_point_3, abs=0.03)

    def test_p_norm(self):
        points = np.array([[0, 0, 0], [1, 1, 0], [10, 0, 0]], dtype=np.float64)

        num_samples = 1000

        sampler_spherical_neighborhood = RegularSampler(
            points,
            num_samples=num_samples,
            radius=np.sqrt(2) - 0.01,
            p=2,
            generator=np.random.default_rng(seed=42),
        )
        sampled_indices_spherical_neighborhood = np.array(list(sampler_spherical_neighborhood))

        sampler_rectangular_neighborhood = RegularSampler(
            points,
            num_samples=num_samples,
            radius=np.sqrt(2) - 0.01,
            p=np.inf,
            generator=np.random.default_rng(seed=42),
        )
        sampled_indices_rectangular_neighborhood = np.array(list(sampler_rectangular_neighborhood))

        # with spherical neighborhoods, all points are separate and should be sampled with the same probability
        assert 0.33 == pytest.approx((sampled_indices_spherical_neighborhood == 0).sum() / num_samples, abs=0.03)
        assert 0.33 == pytest.approx((sampled_indices_spherical_neighborhood == 1).sum() / num_samples, abs=0.03)
        assert 0.33 == pytest.approx((sampled_indices_spherical_neighborhood == 2).sum() / num_samples, abs=0.03)

        # with rectangular neighborhoods, the first two points are neighbors and, thus, should be sampled slightly
        # less frequent than the third one
        assert (sampled_indices_rectangular_neighborhood == 2).sum() > (
            sampled_indices_rectangular_neighborhood == 0
        ).sum()
        assert (sampled_indices_rectangular_neighborhood == 2).sum() > (
            sampled_indices_rectangular_neighborhood == 1
        ).sum()

    def test_seed(self, points: npt.NDArray):
        def get_sampled_indices(seed: Optional[int]):
            generator = np.random.default_rng(seed=seed)
            sampler = RegularSampler(points, num_samples=100, radius=0.5, generator=generator)
            return list(sampler)

        sampled_indices_1 = get_sampled_indices(seed=42)
        sampled_indices_2 = get_sampled_indices(seed=42)
        sampled_indices_3 = get_sampled_indices(seed=None)

        # using the same seed should yield identical results, which differ from using a random seed
        assert sampled_indices_1 == sampled_indices_2
        assert sampled_indices_1 != sampled_indices_3

    def test_invalid_points(self):
        invalid_points = np.array([0.0, 0.5, 1.0])
        with pytest.raises(ValueError):
            RegularSampler(invalid_points, num_samples=3, radius=0.5)

    def test_invalid_num_samples(self, points: npt.NDArray):
        with pytest.raises(ValueError):
            RegularSampler(points, num_samples=0, radius=0.5)

    def test_invalid_radius(self, points: npt.NDArray):
        with pytest.raises(ValueError):
            RegularSampler(points, num_samples=3, radius=-1.0)

    def test_invalid_class_weights(self, points: npt.NDArray):
        point_weights = np.full(len(points), fill_value=-1, dtype=np.float64)

        with pytest.raises(ValueError):
            RegularSampler(points, num_samples=3, radius=0.5, point_weights=point_weights)

        point_weights = np.zeros(len(points), dtype=np.float64)

        with pytest.raises(ValueError):
            RegularSampler(points, num_samples=3, radius=0.5, point_weights=point_weights)

        point_weights = np.random.rand(len(points) + 1)

        with pytest.raises(ValueError):
            RegularSampler(points, num_samples=3, radius=0.5, point_weights=point_weights)

    def test_invalid_dim(self, points: npt.NDArray):
        with pytest.raises(ValueError):
            RegularSampler(points, num_samples=3, radius=1.0, dim=0)

    def test_invalid_p_norm(self, points: npt.NDArray):
        with pytest.raises(ValueError):
            RegularSampler(points, num_samples=3, radius=1.0, p=-1)
