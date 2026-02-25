"""Tests for pointtorch_dev.applications.tree_segmentation."""

from typing import Literal

import numpy as np
import pytest
from pointtorch import PointCloud

from pointtorch_dev.applications.tree_segmentation import get_tree_center


class TestTreeSegmentation:
    """Tests for pointtorch_dev.applications.tree_segmentation."""

    @pytest.fixture
    def point_cloud(self):
        return PointCloud(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), columns=["x", "y", "z"])

    def test_get_tree_center_for_instance_v1(self, point_cloud: PointCloud):
        point_cloud["classification"] = np.array([2, 2, 4], dtype=np.int64)
        class_to_id = {
            "Low vegetation": 0,
            "Terrain": 1,
            "Stem": 2,
            "Live branches": 3,
            "Woody branches": 4,
        }
        expected_tree_center = np.array([0.5, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset="ForInstanceV1", target_z=1.5)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    @pytest.mark.parametrize("dataset", ("Boreal3d", "ForInstanceV2"))
    def test_get_tree_center_boreal_3d_for_instance_v2(
        self, dataset: Literal["Boreal3d", "ForInstanceV2"], point_cloud: PointCloud
    ):
        point_cloud["classification"] = np.array([1, 1, 2], dtype=np.int64)
        class_to_id = {
            "Ground": 0,
            "Wood": 1,
            "Leaf": 2,
        }
        expected_tree_center = np.array([0.5, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset=dataset, target_z=1.5)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    def test_get_tree_center_forest_semantic(self, point_cloud: PointCloud):
        point_cloud["classification"] = np.array([1, 1, 3], dtype=np.int64)
        class_to_id = {
            "Ground": 0,
            "Trunk": 1,
            "First-order branch": 2,
            "Higher-order branch": 3,
            "Foliage": 4,
        }
        expected_tree_center = np.array([0.5, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset="ForestSemantic", target_z=1.5)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    def test_get_tree_center_nibio_mls(self, point_cloud: PointCloud):
        point_cloud["classification"] = np.array([3, 3, 1], dtype=np.int64)
        class_to_id = {
            "Ground": 0,
            "Vegetation": 1,
            "Lying deadwood": 2,
            "Stem": 3,
        }
        expected_tree_center = np.array([0.5, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset="NibioMls", target_z=1.5)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    @pytest.mark.parametrize("dataset", ("Benchmarking", "LAUTx", "TreeLearn"))
    def test_get_tree_center_benchmarking_laut_x_tree_learn(
        self, dataset: Literal["Benchmarking", "LAUTx", "TreeLearn"], point_cloud: PointCloud
    ):
        point_cloud["classification"] = np.array([1, 1, 0], dtype=np.int64)
        class_to_id = {
            "Non-tree": 0,
            "Tree": 1,
        }
        expected_tree_center = np.array([0.5, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset=dataset, target_z=1.5)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    def test_get_tree_center_verticality_filtering(
        self,
        point_cloud: PointCloud,
    ):
        point_cloud["classification"] = np.array([1, 1, 0], dtype=np.int64)
        point_cloud["verticality"] = np.array([1, 0.3, 1], dtype=np.float64)
        class_to_id = {
            "Non-tree": 0,
            "Tree": 1,
        }
        expected_tree_center = np.array([0, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(
            point_cloud, class_to_id, dataset="TreeLearn", target_z=1.5, verticality_threshold=0.5
        )

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    @pytest.mark.parametrize("use_large_point_cloud", (True, False))
    def test_get_tree_center_stem_points_height_filtering(
        self,
        use_large_point_cloud: bool,
        point_cloud: PointCloud,
    ):
        if use_large_point_cloud:
            xyz = np.zeros((2000, 3), dtype=np.float64)
            xyz[12, 0] = 1
            xyz[:, 2] = np.arange(2000, dtype=np.float64)
            xyz = np.random.permutation(xyz)

            point_cloud = PointCloud(xyz, columns=["x", "y", "z"])
            point_cloud["classification"] = 1
        else:
            point_cloud["z"] = np.array([0, 2, 0], dtype=np.float64)
            point_cloud["classification"] = np.array([1, 1, 0], dtype=np.int64)

        class_to_id = {
            "Non-tree": 0,
            "Tree": 1,
        }

        if use_large_point_cloud:
            expected_tree_center = np.array([1, 0, 12], dtype=np.float64)
        else:
            expected_tree_center = np.array([1, 0, 2], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset="TreeLearn", target_z=2)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    def test_get_tree_center_no_stem_points_in_height_range(
        self,
        point_cloud: PointCloud,
    ):
        point_cloud["classification"] = np.array([1, 1, 0], dtype=np.int64)
        class_to_id = {
            "Non-tree": 0,
            "Tree": 1,
        }
        expected_tree_center = np.array([0.5, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset="TreeLearn", target_z=1.5)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    def test_get_tree_center_no_stem_points(
        self,
        point_cloud: PointCloud,
    ):
        point_cloud["classification"] = np.array([3, 3, 0], dtype=np.int64)
        class_to_id = {
            "Low vegetation": 0,
            "Terrain": 1,
            "Stem": 2,
            "Live branches": 3,
            "Woody branches": 4,
        }
        expected_tree_center = np.array([0.5, 0, 1.5], dtype=np.float64)

        tree_center = get_tree_center(point_cloud, class_to_id, dataset="ForInstanceV1", target_z=1.5)

        np.testing.assert_array_equal(tree_center, expected_tree_center)

    def test_get_tree_center_empty_point_cloud(self):
        with pytest.raises(ValueError):
            get_tree_center(PointCloud([], columns=["x", "y", "z"]), {"class_1": 0}, dataset="ForInstanceV1")

    def test_get_tree_center_invalid_dataset(self, point_cloud: PointCloud):
        with pytest.raises(ValueError):
            get_tree_center(point_cloud, {"class_1": 0}, dataset="invalid_dataset")
