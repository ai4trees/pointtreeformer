"""Tests for pointtorch.transforms.MultiViewGenerator"""

from pathlib import Path

import numpy
from pointtorch import PointCloud
import pytest

from pointtorch_dev.transforms import MultiViewGenerator, RandomJitter


class TestMultiViewGenerator:
    """Tests for pointtorch.transforms.MultiViewGenerator"""

    @pytest.fixture
    def point_cloud(self):
        return PointCloud(numpy.random.randn(50, 3), columns=["x", "y", "z"])

    def test_overlapping(self, point_cloud):
        view_generator = MultiViewGenerator(
            base_tile_radius=0.7,
            num_global_views=2,
            num_local_views=4,
            global_scale_interval=(1.0, 1.1),
            local_scale_interval=(0.9, 1.0),
        )

        global_views, local_views = view_generator(point_cloud)

        principal_view = global_views[0]

        for view in global_views + local_views:
            assert numpy.isin(view, principal_view).any()

    def test_ranges(self, point_cloud):  # pylint: disable=too-many-locals
        base_radius = 0.3
        global_scale_interval = (1.0, 1.1)
        local_scale_interval = (0.9, 1.0)

        view_generator = MultiViewGenerator(
            base_tile_radius=base_radius,
            num_global_views=2,
            num_local_views=4,
            global_scale_interval=global_scale_interval,
            local_scale_interval=local_scale_interval,
        )

        global_views, local_views = view_generator(point_cloud, principal_view_radius=0.3)

        for local_view in local_views:
            x_min, y_min, z_min = local_view[["x", "y", "z"]].to_numpy().min(axis=0)
            x_max, y_max, z_max = local_view[["x", "y", "z"]].to_numpy().max(axis=0)

            x_range = x_max - x_min
            y_range = y_max - y_min
            z_range = z_max - z_min

            assert x_range <= local_scale_interval[1] * base_radius * 2
            assert y_range <= local_scale_interval[1] * base_radius * 2
            assert z_range <= local_scale_interval[1] * base_radius * 2

        for global_view in global_views:
            x_min, y_min, z_min = global_view[["x", "y", "z"]].to_numpy().min(axis=0)
            x_max, y_max, z_max = global_view[["x", "y", "z"]].to_numpy().max(axis=0)

            x_range = x_max - x_min
            y_range = y_max - y_min
            z_range = z_max - z_min

            assert x_range <= global_scale_interval[1] * base_radius * 2
            assert y_range <= global_scale_interval[1] * base_radius * 2

    def test_get_view(self):
        point_cloud = PointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.1, 0.1, 0.1]], columns=["x", "y", "z"])

        view_generator = MultiViewGenerator(
            base_tile_radius=0.2,
            num_global_views=1,
            num_local_views=0,
        )

        global_views, _ = view_generator(
            point_cloud, principal_center_point=numpy.array([0, 0, 0]), principal_view_radius=0.2
        )

        principal_view = global_views[0]

        expected = numpy.array([[0, 0, 0], [0.1, 0.1, 0.1]])
        numpy.testing.assert_array_equal(numpy.sort(principal_view.xyz(), axis=0), numpy.sort(expected, axis=0))

    def test_clustering(self, point_cloud):
        first_cluster = point_cloud
        second_cluster = first_cluster + [50, 50, 50]

        principal_center_point = numpy.random.default_rng().choice(first_cluster)

        point_cloud = PointCloud(numpy.concatenate([first_cluster, second_cluster]), columns=["x", "y", "z"])

        view_generator = MultiViewGenerator(
            base_tile_radius=1.0,
        )

        global_views, local_views = view_generator(
            point_cloud,
            principal_center_point=principal_center_point,
        )

        for view in global_views + local_views:
            assert numpy.isin(view, first_cluster).all()

    def test_transform(self, point_cloud):

        def make_transform(seed):
            generator = numpy.random.default_rng(seed=seed)
            transform = RandomJitter(generator=generator)

            return transform

        first_transform = make_transform(seed=42)
        second_transform = make_transform(seed=42)

        view_generator = MultiViewGenerator(
            num_global_views=1, num_local_views=0, base_tile_radius=0.7, universal_transforms=[first_transform]
        )

        transformed_point_cloud = second_transform(point_cloud)

        global_views, _ = view_generator(point_cloud, principal_view_radius=50.0)
        principal_view = global_views[0]

        numpy.testing.assert_array_equal(
            numpy.sort(transformed_point_cloud.xyz(), axis=0), numpy.sort(principal_view.xyz(), axis=0)
        )

    def test_write_views(self, tmp_path, point_cloud):
        view_generator = MultiViewGenerator(
            num_global_views=1, num_local_views=1, base_tile_radius=1.0, cache_dir=tmp_path, write_views=True
        )

        view_generator(point_cloud)

        expected_global_path = Path(tmp_path / "global_view_0.ply")
        expected_local_path = Path(tmp_path / "local_view_0.ply")

        assert expected_global_path.is_file()
        assert expected_local_path.is_file()

    def test_get_maximum_scale(self):
        view_generator = MultiViewGenerator(
            base_tile_radius=1.0,
            global_scale_interval=(1.2, 1.5),
            local_scale_interval=(0.5, 0.8),
        )

        expected_maximum_scale = 1.5

        assert expected_maximum_scale == view_generator.get_maximum_scale()

    def test_invalid_num_views(self):

        with pytest.raises(ValueError):
            MultiViewGenerator(base_tile_radius=1.0, num_global_views=0)

        with pytest.raises(ValueError):
            MultiViewGenerator(base_tile_radius=1.0, num_local_views=-1)

    def test_invalid_dimensions(self):

        with pytest.raises(ValueError):
            MultiViewGenerator(base_tile_radius=1.0, num_global_dimensions=0)

        with pytest.raises(ValueError):
            MultiViewGenerator(base_tile_radius=1.0, num_local_dimensions=0)

        with pytest.raises(ValueError):
            MultiViewGenerator(base_tile_radius=1.0, num_global_dimensions=4)

        with pytest.raises(ValueError):
            MultiViewGenerator(base_tile_radius=1.0, num_local_dimensions=4)

    def test_invalid_caching(self):

        with pytest.raises(ValueError):
            MultiViewGenerator(base_tile_radius=1.0, write_views=True)

    def test_cutoff_mask(self):
        point_cloud = PointCloud(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], columns=["x", "y", "z"]
        )
        cutoff_intervals = {"x": (0.45, 0.55), "y": (0.45, 0.55), "z": (0.45, 0.55)}

        view_generator = MultiViewGenerator(
            base_tile_radius=0.5,
            cutoff_intervals=cutoff_intervals,
            num_global_views=1,
            num_local_views=0,
            num_global_dimensions=3,
        )

        global_views, _ = view_generator(point_cloud, principal_view_radius=0.2)
        principal_view = global_views[0]

        # cutoffs should only allow point (0, 0, 0) as principal center point, radius should result in that being the
        # only point in the view
        numpy.testing.assert_array_equal(principal_view.xyz(), numpy.array([[0, 0, 0]]))

    def test_invalid_cutoffs(self, point_cloud):
        view_generator = MultiViewGenerator(base_tile_radius=1.0, cutoff_intervals={"u": (0.1, 0.9)})

        with pytest.raises(ValueError):
            view_generator(point_cloud)

    def test_non_float_columns(self):
        point_cloud = PointCloud([[0.0, 0.0, 0.0, 2]], columns=["x", "y", "z", "int"])
        view_generator = MultiViewGenerator(
            base_tile_radius=1.0, num_global_views=1, num_local_views=0, columns=["x", "y", "z", "int"]
        )
        global_views, _ = view_generator(point_cloud)
        principal_view = global_views[0]

        expected = PointCloud(
            [[0, 0, 0, 2, 0, 0, 0, 2]],
            columns=["x", "y", "z", "int", "x_original", "y_original", "z_original", "int_original"],
        )

        numpy.testing.assert_array_equal(principal_view, expected)

        assert principal_view["x"].dtype in [numpy.float32, numpy.float64, float]
        assert principal_view["x_original"].dtype in [numpy.float32, numpy.float64, float]
        assert principal_view["int"].dtype in [numpy.int32, numpy.int64, int]
        assert principal_view["int_original"].dtype in [numpy.int32, numpy.int64, int]
