"""Tests for pointtorch.transforms.TreeMixer."""  # pylint: disable=too-many-lines

from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pytest
from scipy.spatial.distance import cdist

from pointtorch import PointCloud
from pointtorch_dev.transforms import TreeMixer


class MockPanopticSegmentationDataset:
    """
    Mock dataset sharing the tree mixing-relevant interface of pointtorch_dev.dataloading.PanopticSegmentationDataset.
    """

    def __init__(
        self,
        point_cloud: PointCloud,
        *,
        instance_id_column: str = "instance_id",
        invalid_instance_id: int = -1,
    ):
        self.dataset_id = point_cloud.identifier
        self._point_cloud = point_cloud
        self._instance_id_column = instance_id_column
        self._invalid_instance_id = invalid_instance_id

        self._instance_origins: Optional[npt.NDArray] = None
        self._instance_shapes: Optional[npt.NDArray] = None
        self._instance_sizes: Optional[npt.NDArray] = None
        if instance_id_column in point_cloud.columns:
            unique_instance_ids = np.unique(point_cloud[instance_id_column])
            unique_instance_ids = unique_instance_ids[unique_instance_ids != invalid_instance_id]

            self._instance_origins = np.empty((len(unique_instance_ids), 3))
            self._instance_shapes = np.empty((len(unique_instance_ids), 2))
            self._instance_sizes = np.empty((len(unique_instance_ids),))

            for i, instance_id in enumerate(unique_instance_ids):
                instance_xyz = point_cloud.loc[
                    point_cloud[instance_id_column] == instance_id, ["x", "y", "z"]
                ].to_numpy()
                instance_center_xy = instance_xyz[:, :2].mean(axis=0)
                instance_min_z = instance_xyz[:, 2].min(axis=0)

                self._instance_origins[i] = np.concatenate([instance_center_xy, np.array([instance_min_z])])
                width = np.max(np.linalg.norm(instance_xyz[:, :2] - instance_center_xy, axis=1))
                height = instance_xyz[:, 2].max(axis=0) - instance_min_z
                self._instance_shapes[i] = np.array([width, height])
                self._instance_sizes[i] = len(instance_center_xy)

    def instance_data(self) -> Tuple[Optional[npt.NDArray], Optional[npt.NDArray], Optional[npt.NDArray]]:
        has_valid_instances = False
        if self._instance_id_column in self._point_cloud.columns:
            instance_labels = self._point_cloud[self._instance_id_column]
            instance_labels = instance_labels[instance_labels != self._invalid_instance_id]
            has_valid_instances = len(instance_labels) > 0

        if has_valid_instances:
            return self._instance_origins, self._instance_shapes, self._instance_sizes

        return None, None, None

    def get_instances_by_id(self, instance_ids: npt.NDArray) -> List[PointCloud]:
        return [
            PointCloud(self._point_cloud[self._point_cloud[self._instance_id_column] == instance_id])
            for instance_id in instance_ids
        ]


class TestTreeMixer:  # pylint: disable=too-many-public-methods
    """Tests for pointtorch.transforms.TreeMixer."""

    @staticmethod
    def _replaced_instance_ids(
        before: PointCloud, after: PointCloud, instance_id_column: str = "instance_id", invalid_instance_id: int = -1
    ) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """
        Retrieves IDs of instances that were changed by the tree mixer. This helper utilizes that the fixture datasets
        contain instances with an even/uneven number of points, respectively, and that each dataset has its instance IDs
        sorted by the instance's number of points.

        Args:
            before: Point cloud before applying the tree mixer.
            after: Point cloud after applying the tree mixer.
            instance_id_column: Name of the column containing instance IDs. Defaults to :code:`"instance_id"`.
            invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.

        Returns: A tuple with the following elements:
            :code:`replaced_instance_ids`: IDs of the instances that were replaced by the tree mixer.
            :code:`replacement_dataset_indices`: Indices of the datasets from which the replacement instances were
                taken.
            :code:`replacement_instance_ids`: IDs of the replacement instances that were inserted by the tree mixer.
        """

        before_instance_ids = before.loc[
            before[instance_id_column] != invalid_instance_id, instance_id_column
        ].to_numpy()
        before_unique_ids, before_id_counts = np.unique(before_instance_ids, return_counts=True)
        after_instance_ids = after.loc[after[instance_id_column] != invalid_instance_id, instance_id_column].to_numpy()
        after_unique_ids, after_id_counts = np.unique(after_instance_ids, return_counts=True)

        if not np.array_equal(before_unique_ids, after_unique_ids):
            raise ValueError("Instance IDs of point cloud before and after do not match.")

        changed_mask = np.invert(np.equal(before_id_counts, after_id_counts))
        changed_indices = changed_mask.nonzero()[0]

        # instances in first dataset have an even number of points and instances in second dataset an odd number of
        # points
        dataset_indices = after_id_counts[changed_indices] % 2

        # first instance in has 2/3 points in first/second dataset, second instance has 4/6 points
        replacement_instance_ids = np.where(after_id_counts[changed_indices] <= 3, 0, 1)

        return before_unique_ids[changed_indices], dataset_indices, replacement_instance_ids

    @pytest.fixture
    def point_clouds(self) -> List[PointCloud]:
        columns = ["x", "y", "z", "classification", "instance_id"]
        all_data = [
            [
                [0, 0, 0, 2, 0],  # instance 0
                [0.1, 0.1, 0.1, 3, 0],
                [3, 3, 3, 2, 1],  # instance 1
                [3.1, 3.1, 3.1, 3, 1],
                [4.2, 4.2, 4.2, 3, 1],
                [4.3, 4.3, 4.3, 3, 1],
                [0.2, 0.2, 0.2, 0, -1],  # points of no instance
                [7, 7, 7, 1, -1],
            ],
            [
                [6, 6, 6, 1, 0],  # instance 2
                [6.3, 6.3, 6.3, 2, 0],
                [7.2, 7.2, 7.2, 1, 0],
                [1, 1, 1, 2, 1],  # instance 3
                [1.5, 1.5, 1.5, 2, 1],
                [2, 2, 2, 2, 1],
                [4, 4, 4, 2, 1],
                [6, 6, 6, 2, 1],
            ],
        ]

        return [PointCloud(data, columns=columns, identifier=f"point_cloud_{idx}") for idx, data in enumerate(all_data)]

    @pytest.fixture
    def datasets(self, point_clouds: List[PointCloud]) -> List[MockPanopticSegmentationDataset]:
        return [MockPanopticSegmentationDataset(point_cloud) for point_cloud in point_clouds]

    @pytest.fixture
    def input_point_cloud(self) -> PointCloud:
        return PointCloud(
            [[3, 3, 3, 1, 1], [7, 7, 7, 2, -1], [0.1, 0.1, 0.1, 1, 0]],  # from instance 1, no instance and instance 0
            columns=["x", "y", "z", "classification", "instance_id"],
            identifier="point_cloud_0",
        )

    @pytest.fixture
    def id_to_class(self) -> Dict[int, str]:
        return {
            0: "terrain",
            1: "low vegetation",
            2: "stem",
            3: "crown",
        }

    @pytest.fixture
    def class_to_id_per_labeling_type(self) -> Dict[str, Dict[str, int]]:
        return {
            "stem_crown": {
                "terrain": 0,
                "low vegetation": 1,
                "stem": 2,
                "crown": 3,
            },
            "wood_leaf": {
                "terrain": 0,
                "wood": 1,
                "leaf": 2,
            },
        }

    @pytest.fixture
    def class_aggregation_per_labeling_type(self) -> Dict[str, Dict[str, List[str]]]:
        return {
            "stem_crown": {
                "terrain": ["terrain"],
                "low vegetation": ["low vegetation"],
                "stem": ["stem"],
                "crown": ["crown"],
            },
            "wood_leaf": {"terrain": ["terrain"], "wood": ["stem"], "leaf": ["crown", "low vegetation"]},
        }

    @pytest.fixture
    def labeling_types(self) -> List[str]:
        return ["stem_crown", "wood_leaf"]

    @pytest.fixture
    def unlabeled_class_id(self) -> int:
        return -1

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("instance_id_column", ["instance_id", "dummy_column"])
    @pytest.mark.parametrize("invalid_instance_id", [-1, 0])
    def test_tree_mixer(  # pylint: disable=too-many-locals
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        inplace: bool,
        instance_id_column: str,
        invalid_instance_id: int,
    ):
        start_instance_id = invalid_instance_id + 1
        for dataset in datasets:
            dataset._point_cloud.rename(  # pylint: disable=protected-access
                columns={"instance_id": instance_id_column}, inplace=True
            )
            dataset._instance_id_column = instance_id_column  # pylint: disable=protected-access
            dataset._point_cloud[instance_id_column] += start_instance_id  # pylint: disable=protected-access
        input_point_cloud.rename(columns={"instance_id": instance_id_column}, inplace=True)
        input_point_cloud[instance_id_column] += start_instance_id

        original_input_point_cloud = input_point_cloud.copy()

        num_calls = 50
        mixer = TreeMixer(
            inplace=inplace, instance_id_column=instance_id_column, invalid_instance_id=invalid_instance_id
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        results = [mixer(input_point_cloud) for _ in range(num_calls)]
        transformed_point_clouds = [result[0] for result in results]
        switched_ids = [result[1] for result in results]
        inserted_instance_sizes = [result[2] for result in results]

        for column in original_input_point_cloud.columns:
            assert column in transformed_point_clouds[0].columns
        assert len(switched_ids) == len(inserted_instance_sizes)

        # even with default mixing parameters, there should be some instance replacement applied over multiple calls
        replacement_data = [
            self._replaced_instance_ids(
                original_input_point_cloud,
                transformed_point_cloud,
                instance_id_column=instance_id_column,
                invalid_instance_id=invalid_instance_id,
            )
            for transformed_point_cloud in transformed_point_clouds
        ]
        num_replacements = np.array([len(replaced_ids) for (replaced_ids, _, _) in replacement_data])
        np.testing.assert_array_equal(num_replacements, [len(x) for x in switched_ids])
        assert (num_replacements > 0).any()

        first_idx_with_replacements = np.argmax(num_replacements > 0)
        transformed_point_cloud = transformed_point_clouds[first_idx_with_replacements]

        for instance_id in transformed_point_cloud[instance_id_column].unique():
            if instance_id == invalid_instance_id:
                continue
            original_instance_mask = original_input_point_cloud[instance_id_column].to_numpy() == instance_id
            transformed_instance_mask = transformed_point_cloud[instance_id_column].to_numpy() == instance_id
            if instance_id in switched_ids[first_idx_with_replacements]:
                assert (
                    original_instance_mask.sum() != transformed_instance_mask.sum()
                    or (
                        original_input_point_cloud[original_instance_mask].xyz()
                        != transformed_point_cloud[transformed_instance_mask].xyz()
                    ).any()
                )
                assert transformed_point_cloud.loc[transformed_instance_mask, "instance_is_swapped"].all()

                replacement_dataset_indices = replacement_data[first_idx_with_replacements][1]
                replacement_instance_ids = replacement_data[first_idx_with_replacements][2]
                expected_inserted_instance_sizes = np.array(
                    [
                        datasets[dataset_idx].instance_data()[2][instance_id - start_instance_id]
                        for dataset_idx, instance_id in zip(replacement_dataset_indices, replacement_instance_ids)
                    ]
                )
                np.testing.assert_array_equal(
                    inserted_instance_sizes[first_idx_with_replacements], expected_inserted_instance_sizes
                )
            else:
                np.testing.assert_array_equal(
                    original_input_point_cloud[original_instance_mask].xyz(),
                    transformed_point_cloud[transformed_instance_mask].xyz(),
                )
                assert not transformed_point_cloud.loc[transformed_instance_mask, "instance_is_swapped"].any()

        if inplace:
            transformed_point_clouds[0].equals(input_point_cloud)
        else:
            original_input_point_cloud.equals(input_point_cloud)

    @pytest.mark.parametrize("max_num_replacements_per_input", [None, 0, 1, 2])
    def test_max_num_replacements_per_input(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        max_num_replacements_per_input: Optional[int],
    ):
        mixer = TreeMixer(
            replace_probability_per_instance=1, max_num_replacements_per_input=max_num_replacements_per_input
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(input_point_cloud)

        # with replace probability of 1, verify number of replacements equals specified max. amount (unbounded for None)
        replaced_instance_ids, _, _ = self._replaced_instance_ids(input_point_cloud, transformed_point_cloud)
        if max_num_replacements_per_input is None:
            assert len(replaced_instance_ids) == 2
            unique_instance_ids = input_point_cloud["instance_id"].unique()
            unique_instance_ids = unique_instance_ids[unique_instance_ids != -1]
            np.testing.assert_array_equal(np.arange(len(unique_instance_ids), dtype=np.int64), sorted(switched_ids))
        else:
            assert len(replaced_instance_ids) == max_num_replacements_per_input
            assert len(switched_ids) == max_num_replacements_per_input
            assert len(inserted_instance_sizes) == max_num_replacements_per_input

    @pytest.mark.parametrize("max_shape_deviation_to_replaced_instance", [None, 0.1])
    def test_max_shape_deviation_to_replaced_instance(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        max_shape_deviation_to_replaced_instance: Optional[float],
    ):
        num_calls = 1000
        mixer = TreeMixer(
            replace_probability_per_instance=1,
            max_shape_deviation_to_replaced_instance=max_shape_deviation_to_replaced_instance,
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_clouds = [mixer(input_point_cloud)[0] for _ in range(num_calls)]

        all_replacement_data = [
            self._replaced_instance_ids(input_point_cloud, transformed_point_cloud)
            for transformed_point_cloud in transformed_point_clouds
        ]
        total_num_replacements = num_calls * 2

        # create array of instance IDs that are unique over all datasets for easier further processing
        replacement_dataset_indices = np.concatenate([replacement_data[1] for replacement_data in all_replacement_data])
        replacement_dataset_indices[replacement_dataset_indices == 1] = 2
        replacement_instance_ids = np.concatenate([replacement_data[2] for replacement_data in all_replacement_data])
        replacement_instance_ids = replacement_instance_ids + replacement_dataset_indices

        # count unique replacement IDs per replaced instance for fine differentiation
        replacement_instance_id_counts_0 = np.bincount(replacement_instance_ids[0::2], minlength=4)
        replacement_instance_id_counts_1 = np.bincount(replacement_instance_ids[1::2], minlength=4)

        # if None, replacements are uniformly distributed over all instances, else dependent of shape difference
        if max_shape_deviation_to_replaced_instance is None:
            expected_ratio_0 = np.array([0.25, 0.25, 0.25, 0.25])
            expected_ratio_1 = np.array([0.25, 0.25, 0.25, 0.25])
        else:
            expected_ratio_0 = np.array([1, 0, 0, 0])
            expected_ratio_1 = np.array([0, 0.5, 0.5, 0])  # instance 1 of point cloud 2 barely in shape range

        # use rather high tolerance of 0.2 because of low number of samples in order to limit test time execution
        assert replacement_instance_id_counts_0 == pytest.approx(expected_ratio_0 * total_num_replacements / 2, rel=0.2)
        assert replacement_instance_id_counts_1 == pytest.approx(expected_ratio_1 * total_num_replacements / 2, rel=0.2)

    @pytest.mark.parametrize("randomly_rotate_replacements", [True, False])
    def test_randomly_rotate_replacements(  # pylint: disable=too-many-locals
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        randomly_rotate_replacements: bool,
    ):
        mixer = TreeMixer(
            replace_probability_per_instance=1,
            randomly_rotate_replacements=randomly_rotate_replacements,
            rescale_to_replaced_instance=False,
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_cloud, switched_ids, inserted_instance_ids = mixer(input_point_cloud)

        replaced_instance_ids, replacement_dataset_indices, replacement_instance_ids = self._replaced_instance_ids(
            input_point_cloud, transformed_point_cloud
        )

        np.testing.assert_array_equal(sorted(replaced_instance_ids), sorted(switched_ids))
        assert len(switched_ids) == len(inserted_instance_ids)

        transformed_dataset = MockPanopticSegmentationDataset(transformed_point_cloud)

        transformed_origins = transformed_dataset.instance_data()[0][replaced_instance_ids]  # type: ignore[index]
        orig_origins = [
            datasets[dataset_idx].instance_data()[0][np.array([instance_id])]
            for dataset_idx, instance_id in zip(replacement_dataset_indices, replacement_instance_ids)
        ]

        transformed_replacement_instances = [
            instance.xyz() for instance in transformed_dataset.get_instances_by_id(replaced_instance_ids)
        ]
        orig_replacement_instances = [
            datasets[dataset_idx].get_instances_by_id(np.array([instance_id]))[0].xyz()
            for dataset_idx, instance_id in zip(replacement_dataset_indices, replacement_instance_ids)
        ]

        # if NOT rotating, the replacements have identical coordinates as originally apart from the origin translations,
        # but the relative point alignment (as measured by the distances between all point pairs) is the same anyway
        for transformed_origin, transformed_instance, orig_origin, orig_instance in zip(
            transformed_origins, transformed_replacement_instances, orig_origins, orig_replacement_instances
        ):
            transformed_cdist = cdist(transformed_instance, transformed_instance)
            orig_cdist = cdist(orig_instance, orig_instance)
            np.testing.assert_array_almost_equal(transformed_cdist, orig_cdist)

            instances_equal = np.isclose(transformed_instance, orig_instance + (transformed_origin - orig_origin)).all()
            assert instances_equal == (not randomly_rotate_replacements)

    @pytest.mark.parametrize("replace_probability_per_instance", [0, 0.5, 1])
    def test_replace_probability_per_instance(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        replace_probability_per_instance: float,
    ):
        num_calls = 500
        mixer = TreeMixer(replace_probability_per_instance=replace_probability_per_instance)
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_clouds = [mixer(input_point_cloud)[0] for _ in range(num_calls)]

        num_replacements = [
            len(self._replaced_instance_ids(input_point_cloud, transformed_point_cloud)[0])
            for transformed_point_cloud in transformed_point_clouds
        ]
        replacement_ratio = sum(num_replacements) / (num_calls * 2)

        # verify the proportion of replacements over multiple calls equals the specified probability
        # => a probability of 0 or 1 gives a sampling-independent result (never or always replace an instance)
        if replace_probability_per_instance in [0, 1]:
            assert replacement_ratio == replace_probability_per_instance
        else:
            assert replacement_ratio == pytest.approx(replace_probability_per_instance, rel=0.2)

    @pytest.mark.parametrize("rescale_to_replaced_instance", [True, False])
    def test_rescale_to_replaced_instance(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        rescale_to_replaced_instance: bool,
    ):
        def get_instance_shapes(dataset: MockPanopticSegmentationDataset, instance_ids: npt.NDArray) -> npt.NDArray:
            return dataset.instance_data()[1][instance_ids]  # type: ignore[index]

        mixer = TreeMixer(replace_probability_per_instance=1, rescale_to_replaced_instance=rescale_to_replaced_instance)
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(input_point_cloud)

        replaced_instance_ids, replacement_dataset_indices, replacement_instance_ids = self._replaced_instance_ids(
            input_point_cloud, transformed_point_cloud
        )

        np.testing.assert_array_equal(sorted(replaced_instance_ids), sorted(switched_ids))
        assert len(switched_ids) == len(inserted_instance_sizes)

        replaced_shapes = get_instance_shapes(datasets[0], replaced_instance_ids)
        transformed_replacement_shapes = get_instance_shapes(
            MockPanopticSegmentationDataset(transformed_point_cloud), replaced_instance_ids
        )
        orig_replacement_shapes = np.concatenate(
            [
                get_instance_shapes(datasets[dataset_idx], np.array([instance_id]))
                for dataset_idx, instance_id in zip(replacement_dataset_indices, replacement_instance_ids)
            ],
            axis=0,
        )

        # if rescaling, the replacements have the replaced instances' shapes, otherwise they keep their original ones
        if rescale_to_replaced_instance:
            np.testing.assert_array_almost_equal(transformed_replacement_shapes, replaced_shapes)
        else:
            np.testing.assert_array_almost_equal(transformed_replacement_shapes, orig_replacement_shapes)

    @pytest.mark.parametrize("rotate", [True, False])
    @pytest.mark.parametrize("rescale", [True, False])
    def test_full_transformation_of_replacements(  # pylint: disable=too-many-locals
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        rotate: bool,
        rescale: bool,
    ):
        mixer = TreeMixer(
            replace_probability_per_instance=1,
            randomly_rotate_replacements=rotate,
            rescale_to_replaced_instance=rescale,
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(input_point_cloud)

        replaced_instance_ids, replacement_dataset_indices, replacement_instance_ids = self._replaced_instance_ids(
            input_point_cloud, transformed_point_cloud
        )

        np.testing.assert_array_equal(sorted(replaced_instance_ids), sorted(switched_ids))
        assert len(switched_ids) == len(inserted_instance_sizes)

        transformed_dataset = MockPanopticSegmentationDataset(transformed_point_cloud)

        replaced_origins = datasets[0].instance_data()[0][replaced_instance_ids]  # type: ignore[index]
        transformed_origins = transformed_dataset.instance_data()[0][replaced_instance_ids]  # type: ignore[index]

        transformed_replacement_instances = [
            instance.xyz() for instance in transformed_dataset.get_instances_by_id(replaced_instance_ids)
        ]
        orig_replacement_instances = [
            datasets[dataset_idx].get_instances_by_id(np.array([instance_id]))[0].xyz()
            for dataset_idx, instance_id in zip(replacement_dataset_indices, replacement_instance_ids)
        ]

        # The mixer potentially rescales and randomly rotates the replacements, before finally translating them to the
        # position of the replaced instances. In all cases, the replacement instances should have the same origin as
        # their replaced counterparts. Additionally, their relative point alignment (as measured by the distances
        # between all point pairs) should still be identical apart from a potential constant scaling factor.
        for replaced_origin, transformed_origin, transformed_instance, orig_instance in zip(
            replaced_origins, transformed_origins, transformed_replacement_instances, orig_replacement_instances
        ):
            np.testing.assert_array_almost_equal(transformed_origin, replaced_origin)
            transformed_cdist = cdist(transformed_instance, transformed_instance)
            orig_cdist = cdist(orig_instance, orig_instance)
            orig_cdist[np.isclose(orig_cdist, 0)] = 1  # avoid dividing by 0 in the following
            assert transformed_cdist.shape == orig_cdist.shape
            cdist_factor = transformed_cdist / orig_cdist
            cdist_factor = cdist_factor[cdist_factor != 0]  # focus on factor of non-zero values
            assert len(cdist_factor) == 0 or np.allclose(cdist_factor, cdist_factor[0])

    def test_reduce_switch_in_overlaps_with_elastic_distortion(self):
        columns = ["x", "y", "z", "classification", "instance_id"]
        target_point_cloud = PointCloud(
            [
                [0.5, 0.0, 0.0, 1, 0],
                [0.5, 0.0, 0.0, 1, 0],
                [0.0, 0.0, 0.0, 0, -1],
            ],
            columns=columns,
            identifier="target",
        )
        source_point_cloud = PointCloud(
            [
                [0.0, 0.0, 0.0, 1, 0],
                [1.0, 0.0, 0.0, 1, 0],
            ],
            columns=columns,
            identifier="source",
        )

        datasets = [
            MockPanopticSegmentationDataset(target_point_cloud),
            MockPanopticSegmentationDataset(source_point_cloud),
        ]

        mixer = TreeMixer(
            generator=np.random.default_rng(0),
            replace_probability_per_instance=1,
            randomly_rotate_replacements=False,
            rescale_to_replaced_instance=False,
            reduce_overlaps_with_elastic_distortion=True,
            elastic_distortion_voxel_size=1.0,
            elastic_distortion_margin=0.0,
            elastic_distortion_max_offset=1.0,
            elastic_distortion_num_smoothing_iterations=0,
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(target_point_cloud)

        np.testing.assert_array_equal(switched_ids, np.array([0], dtype=np.int64))
        np.testing.assert_array_equal(inserted_instance_sizes, np.array([2.0]))

        swapped_points = transformed_point_cloud[transformed_point_cloud["instance_is_swapped"] == 1]
        swapped_xyz = swapped_points.xyz()

        assert len(swapped_xyz) == 2
        assert not any(np.allclose(point, np.array([0.0, 0.0, 0.0])) for point in swapped_xyz)

    def test_semantic_segmentation_label_remapping(  # pylint: disable=too-many-locals
        self,
        point_clouds: List[PointCloud],
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        id_to_class: Dict[int, str],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        labeling_types: List[str],
        unlabeled_class_id: int,
    ):
        mixer = TreeMixer(
            replace_probability_per_instance=1,
            allow_partial_labels=True,
            id_to_class=id_to_class,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=unlabeled_class_id,
        )
        mixer.set_datasets(datasets, labeling_types=labeling_types)  # type: ignore[arg-type]
        transformed_point_cloud, _, _ = mixer(input_point_cloud)

        replaced_instance_ids, replacement_dataset_indices, replacement_instance_ids = self._replaced_instance_ids(
            input_point_cloud, transformed_point_cloud
        )

        for replaced_instance_id, replacement_dataset_idx, replacement_instance_id in zip(
            replaced_instance_ids, replacement_dataset_indices, replacement_instance_ids
        ):
            inserted_instance = transformed_point_cloud[transformed_point_cloud["instance_id"] == replaced_instance_id]

            replacement_point_cloud = point_clouds[replacement_dataset_idx]
            original_inserted_instance = replacement_point_cloud[
                replacement_point_cloud["instance_id"] == replacement_instance_id
            ]

            if labeling_types[replacement_dataset_idx] == "wood_leaf":
                wood_mask = original_inserted_instance["classification"].to_numpy() == 1
                leaf_mask = original_inserted_instance["classification"].to_numpy() == 2
                assert (inserted_instance.loc[leaf_mask, "classification"] == unlabeled_class_id).all()
                assert (
                    inserted_instance.loc[wood_mask, "classification"]
                    == class_to_id_per_labeling_type["stem_crown"]["stem"]
                ).all()
            else:
                np.testing.assert_array_equal(
                    inserted_instance["classification"], original_inserted_instance["classification"]
                )

    def test_heterogenous_label_types_are_filtered_with_datasets(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        id_to_class: Dict[int, str],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        labeling_types: List[str],
        unlabeled_class_id: int,
    ):
        empty_point_cloud = PointCloud(
            [[0, 0, 0, 0, -1]],
            columns=["x", "y", "z", "classification", "instance_id"],
            identifier="empty_point_cloud",
        )
        datasets = [MockPanopticSegmentationDataset(empty_point_cloud)] + datasets

        mixer = TreeMixer(
            generator=np.random.default_rng(11),
            replace_probability_per_instance=1,
            randomly_rotate_replacements=False,
            rescale_to_replaced_instance=False,
            allow_partial_labels=True,
            id_to_class=id_to_class,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=unlabeled_class_id,
        )
        mixer.set_datasets(datasets, labeling_types=["wood_leaf"] + labeling_types)

        transformed_point_cloud, _, _ = mixer(input_point_cloud)
        inserted_instances = transformed_point_cloud[transformed_point_cloud["instance_is_swapped"] == 1]

        assert set(inserted_instances["classification"]) == {-1, 2}

    def test_seed(self, datasets: List[MockPanopticSegmentationDataset], input_point_cloud: PointCloud):
        num_calls = 50

        def get_transformed_point_clouds(seed: Optional[int], new_seed: Optional[int] = None) -> List[PointCloud]:
            generator = np.random.default_rng(seed)
            mixer = TreeMixer(generator=generator)
            mixer.set_datasets(datasets)  # type: ignore[arg-type]
            if new_seed is not None:
                new_generator = np.random.default_rng(new_seed)
                mixer.generator = new_generator
            return [mixer(input_point_cloud)[0] for _ in range(num_calls)]

        transformed_point_clouds_1 = get_transformed_point_clouds(seed=42)
        transformed_point_clouds_2 = get_transformed_point_clouds(seed=42)
        transformed_point_clouds_3 = get_transformed_point_clouds(seed=0, new_seed=42)
        transformed_point_clouds_4 = get_transformed_point_clouds(seed=None)

        # verify identical result for same seed (also set after initialization) and different result for random seed
        # test for multiple calls because of individually small replacement probabilities
        assert all(transformed_point_clouds_1[i].equals(transformed_point_clouds_2[i]) for i in range(num_calls))
        assert all(transformed_point_clouds_1[i].equals(transformed_point_clouds_3[i]) for i in range(num_calls))
        assert not all(transformed_point_clouds_1[i].equals(transformed_point_clouds_4[i]) for i in range(num_calls))

    @pytest.mark.parametrize("dataset_mode", ["missing", "invalid_ids"])
    def test_no_replacement_on_missing_or_only_invalid_instance_ids_datasets(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        dataset_mode: Literal["missing", "invalid_ids"],
    ):
        if dataset_mode == "missing":
            datasets = []
        else:  # dataset_mode == "invalid_ids"
            for dataset in datasets:
                dataset._point_cloud["instance_id"] = -1  # pylint: disable=protected-access

        mixer = TreeMixer(replace_probability_per_instance=1)
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(input_point_cloud)

        # no datasets are set or contain any instance, so no instances can be replaced (even with probability 1 set)
        replaced_instance_ids, _, _ = self._replaced_instance_ids(input_point_cloud, transformed_point_cloud)
        assert len(replaced_instance_ids) == 0
        assert len(switched_ids) == 0
        assert len(inserted_instance_sizes) == 0

    @pytest.mark.parametrize("invalid_instance_id", [-1, 42])
    def test_no_replacement_on_only_invalid_instance_ids_in_input(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        invalid_instance_id: int,
    ):
        input_point_cloud["instance_id"] = invalid_instance_id

        mixer = TreeMixer(replace_probability_per_instance=1, invalid_instance_id=invalid_instance_id)
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(input_point_cloud)

        # no valid instance is present in the input and could, thus, be replaced (even with probability 1 set)
        replaced_instance_ids, _, _ = self._replaced_instance_ids(
            input_point_cloud, transformed_point_cloud, invalid_instance_id=invalid_instance_id
        )
        assert len(replaced_instance_ids) == 0
        assert len(switched_ids) == 0
        assert len(inserted_instance_sizes) == 0

    def test_no_replacement_on_only_unlabeled_instance_ids(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
    ):
        unlabeled_instance_id = -2
        input_point_cloud["instance_id"] = unlabeled_instance_id

        mixer = TreeMixer(replace_probability_per_instance=1, unlabeled_instance_id=unlabeled_instance_id)
        mixer.set_datasets(datasets)  # type: ignore[arg-type]
        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(input_point_cloud)

        replaced_instance_ids, _, _ = self._replaced_instance_ids(input_point_cloud, transformed_point_cloud)
        assert len(replaced_instance_ids) == 0
        assert len(switched_ids) == 0
        assert len(inserted_instance_sizes) == 0

    def test_replacement_from_only_dataset_with_valid_instance_ids(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
    ):
        datasets[0]._point_cloud["instance_id"] = -1  # pylint: disable=protected-access

        num_calls = 10
        mixer = TreeMixer(replace_probability_per_instance=1)
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        # call will fail, since input point cloud shares ID with first dataset, which is ineligible now and, thus, not
        # buffered by the mixer
        with pytest.raises(ValueError):
            _ = mixer(input_point_cloud)

        input_point_cloud.identifier = "point_cloud_1"

        transformed_point_clouds = [mixer(input_point_cloud)[0] for _ in range(num_calls)]

        # instance replacements solely stem from dataset with index 1, as index 0 does not contain any instances here
        replacement_dataset_indices = np.concatenate(
            [
                self._replaced_instance_ids(input_point_cloud, transformed_point_cloud)[1]
                for transformed_point_cloud in transformed_point_clouds
            ]
        )
        assert np.all(replacement_dataset_indices == 1)

    def test_overwriting_datasets(self, datasets: List[MockPanopticSegmentationDataset], input_point_cloud: PointCloud):
        num_calls = 10
        mixer = TreeMixer(replace_probability_per_instance=1)
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        mixer.set_datasets([])  # effectively unsets the first list of datasets

        transformed_point_clouds = [mixer(input_point_cloud)[0] for _ in range(num_calls)]

        # now, no datasets are set for the mixer object, so no instances can be replaced (even with probability 1 set)
        num_replacements = [
            len(self._replaced_instance_ids(input_point_cloud, transformed_point_cloud)[0])
            for transformed_point_cloud in transformed_point_clouds
        ]
        assert np.all(np.array(num_replacements) == 0)

    def test_switch_out_uses_actual_instance_ids(
        self,
        datasets: List[MockPanopticSegmentationDataset],
    ):
        input_point_cloud = PointCloud(
            [[3, 3, 3, 1, 1], [7, 7, 7, 2, -1]],
            columns=["x", "y", "z", "classification", "instance_id"],
            identifier="point_cloud_0",
        )

        mixer = TreeMixer(
            replace_probability_per_instance=1,
            randomly_rotate_replacements=False,
            rescale_to_replaced_instance=False,
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        transformed_point_cloud, switched_ids, _ = mixer(input_point_cloud)

        np.testing.assert_array_equal(switched_ids, np.array([1], dtype=np.int64))
        np.testing.assert_array_equal(
            np.unique(transformed_point_cloud["instance_id"]), np.array([-1, 1], dtype=np.int64)
        )
        assert len(transformed_point_cloud[transformed_point_cloud["instance_id"] == 1]) > 1

    @pytest.mark.parametrize("overlap_rejection_policy", ["keep_replaced", "leave_empty"])
    def test_max_overlap_filters_insertions(self, overlap_rejection_policy: Literal["keep_replaced", "leave_empty"]):
        columns = ["x", "y", "z", "classification", "instance_id"]
        target_point_cloud = PointCloud(
            [
                [0.0, 0.0, 0.0, 1, 0],
                [0.1, 0.0, 0.0, 1, 0],
                [0.0, 0.05, 0.0, 0, -1],
                [0.05, 0.0, 0.0, 0, -1],
            ],
            columns=columns,
            identifier="target",
        )
        source_point_cloud = PointCloud(
            [
                [1.0, 1.0, 0.0, 1, 0],
                [1.1, 1.0, 0.0, 1, 0],
            ],
            columns=columns,
            identifier="source",
        )

        datasets = [
            MockPanopticSegmentationDataset(target_point_cloud),
            MockPanopticSegmentationDataset(source_point_cloud),
        ]

        mixer = TreeMixer(
            generator=np.random.default_rng(0),
            replace_probability_per_instance=1,
            max_shape_deviation_to_replaced_instance=0,
            randomly_rotate_replacements=False,
            rescale_to_replaced_instance=False,
            max_overlap=0.5,
            max_dist_overlap=0.5,
            overlap_rejection_policy=overlap_rejection_policy,
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        expected_point_cloud = target_point_cloud.copy()
        expected_point_cloud["instance_is_swapped"] = np.zeros(len(expected_point_cloud), dtype=np.uint8)

        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(target_point_cloud)

        if overlap_rejection_policy == "keep_replaced":
            assert len(switched_ids) == 0
            assert len(inserted_instance_sizes) == 0
        else:
            expected_point_cloud = expected_point_cloud.iloc[[2, 3]]
            np.testing.assert_array_equal(switched_ids, np.array([0], dtype=np.int64))
            np.testing.assert_array_equal(inserted_instance_sizes, np.array([0]))

        np.testing.assert_array_equal(
            transformed_point_cloud.to_structured_array(), expected_point_cloud.to_structured_array()
        )

    def test_inserted_tree_voxel_downsampling(self):
        columns = ["x", "y", "z", "classification", "instance_id"]
        target_point_cloud = PointCloud(
            [
                [5.0, 5.0, 0.0, 1, 0],
                [5.2, 5.0, 0.0, 1, 0],
            ],
            columns=columns,
            identifier="target",
        )
        source_point_cloud = PointCloud(
            [
                [0.0, 0.0, 0.0, 1, 0],
                [0.1, 0.0, 0.0, 1, 0],
                [0.2, 0.0, 0.0, 1, 0],
            ],
            columns=columns,
            identifier="source",
        )

        datasets = [
            MockPanopticSegmentationDataset(target_point_cloud),
            MockPanopticSegmentationDataset(source_point_cloud),
        ]

        mixer = TreeMixer(
            generator=np.random.default_rng(0),
            replace_probability_per_instance=1,
            randomly_rotate_replacements=False,
            rescale_to_replaced_instance=False,
            inserted_tree_voxel_size=1.0,
            inserted_tree_point_aggregation="random",
        )
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        transformed_point_cloud, switched_ids, inserted_instance_sizes = mixer(target_point_cloud)

        np.testing.assert_array_equal(switched_ids, np.array([0], dtype=np.int64))
        np.testing.assert_array_equal(inserted_instance_sizes, np.array([1], dtype=np.int64))
        assert len(transformed_point_cloud[transformed_point_cloud["instance_id"] == 0]) == 1

    def test_missing_instance_id_column_in_input(
        self, datasets: List[MockPanopticSegmentationDataset], input_point_cloud: PointCloud
    ):
        input_point_cloud.drop(columns=["instance_id"], inplace=True)

        mixer = TreeMixer()
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            mixer(input_point_cloud)

    @pytest.mark.parametrize("new_dataset_id", [None, "dummy_id"])
    def test_invalid_dataset_id_in_call(
        self,
        datasets: List[MockPanopticSegmentationDataset],
        input_point_cloud: PointCloud,
        new_dataset_id: Optional[str],
    ):
        input_point_cloud.identifier = new_dataset_id

        mixer = TreeMixer()
        mixer.set_datasets(datasets)  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            mixer(input_point_cloud)

    def test_invalid_max_num_replacements_per_input(self):
        with pytest.raises(ValueError):
            TreeMixer(max_num_replacements_per_input=-1)

    def test_invalid_max_shape_deviation_to_replaced_instance(self):
        with pytest.raises(ValueError):
            TreeMixer(max_shape_deviation_to_replaced_instance=-0.5)

    def test_invalid_max_overlap(self):
        with pytest.raises(ValueError):
            TreeMixer(max_overlap=-0.1)

        with pytest.raises(ValueError):
            TreeMixer(max_overlap=1.1)

        with pytest.raises(ValueError):
            TreeMixer(max_dist_overlap=0.0)

        with pytest.raises(ValueError):
            TreeMixer(overlap_rejection_policy="invalid")

        with pytest.raises(ValueError):
            TreeMixer(inserted_tree_voxel_size=0.0)

        with pytest.raises(ValueError):
            TreeMixer(inserted_tree_point_aggregation="invalid")  # type: ignore[arg-type]

    @pytest.mark.parametrize("replace_probability_per_instance", [-0.5, 1.5])
    def test_invalid_replace_probability_per_instance(self, replace_probability_per_instance: float):
        with pytest.raises(ValueError):
            TreeMixer(replace_probability_per_instance=replace_probability_per_instance)

    def test_invalid_heterogenous_label_args(self):
        with pytest.raises(ValueError):
            TreeMixer(class_aggregation_per_labeling_type={"labeling_type_1": {"class_1": ["class_2"]}})

    def test_missing_labeling_types(self, datasets: List[MockPanopticSegmentationDataset]):
        tree_mixer = TreeMixer(
            id_to_class={0: "class_0", 1: "class_1", 2: "class_2"},
            class_aggregation_per_labeling_type={
                "labeling_type_0": {"class_0_0": ["class_0"], "class_0_1": ["class_1"], "class_0_2": ["class_2"]},
                "labeling_type_1": {"class_1_0": ["class_0"], "class_1_1": ["class_1", "class_2"]},
            },
            class_to_id_per_labeling_type={
                "labeling_type_0": {"class_0_0": 0, "class_0_1": 1, "class_0_2": 2},
                "labeling_type_1": {
                    "class_1_0": 0,
                    "class_1_1": 1,
                },
            },
            unlabeled_class_id=-1,
        )
        with pytest.raises(ValueError):
            tree_mixer.set_datasets(datasets)

    def test_mismatched_dataset_and_labeling_type_lengths(self, datasets: List[MockPanopticSegmentationDataset]):
        tree_mixer = TreeMixer()

        with pytest.raises(ValueError):
            tree_mixer.set_datasets(datasets, labeling_types=["labeling_type_0"])
