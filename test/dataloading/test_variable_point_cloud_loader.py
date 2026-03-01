"""Tests for pointtorch.dataloading.VariablePointCloudLoader."""

import math
from typing import Dict, Optional

import pytest
import mock
import numpy
import torch
from torch.utils.data import Dataset

from pointtorch_dev.dataloading import VariablePointCloudLoader


class MockDataset(Dataset):
    """Mock dataset."""

    def __init__(
        self, num_points: int, create_empty_batches: bool = False, multiple_point_count_keys: bool = False
    ) -> None:
        self._num_points = num_points
        self._create_empty_batches = create_empty_batches
        self._multiple_point_count_keys = multiple_point_count_keys
        self.generator = numpy.random.default_rng()

    def __len__(self):
        return self._num_points

    def __getitem__(self, index: int) -> Dict[str, numpy.ndarray]:
        if self._create_empty_batches:
            tile_dict = {"dataset_id": "test", "instance_size_ratios": {}}
            if not self._multiple_point_count_keys:
                tile_dict.update(
                    {
                        "points": numpy.empty((0, 3), dtype=numpy.float64),
                        "point_indices": numpy.empty((0,), dtype=numpy.int64),
                    }
                )
                return tile_dict

            tile_dict.update(
                {
                    "dataset_id": "test",
                    "points_0": numpy.empty((0, 3), dtype=numpy.float64),
                    "point_indices_0": numpy.empty((0,), dtype=numpy.int64),
                    "points_1": numpy.empty((0, 3), dtype=numpy.float64),
                    "point_indices_1": numpy.empty((0,), dtype=numpy.int64),
                    "instance_size_ratios": {},
                }
            )
            return tile_dict

        tile_dict = {"dataset_id": "test", "instance_size_ratios": {0: 0.75, 1: 1.0}}

        if index >= self._num_points:
            raise KeyError()
        num_points = self.generator.integers(1, 10, 1)[0]
        points = self.generator.random((num_points, 3)) + float(index)
        point_indices = numpy.arange(index, index + num_points, dtype=numpy.int64)

        if not self._multiple_point_count_keys:
            tile_dict.update({"points": points, "point_indices": point_indices})
            return tile_dict

        num_points = self.generator.integers(1, 10, 1)[0]
        points_1 = self.generator.random((num_points, 3)) + float(index)
        point_indices_1 = numpy.arange(index, index + num_points, dtype=numpy.int64)

        tile_dict.update(
            {
                "points_0": points,
                "point_indices_0": point_indices,
                "points_1": points_1,
                "point_indices_1": point_indices_1,
            }
        )

        return tile_dict


class TestVariablePointCloudLoader:
    """Tests for pointtorch.dataloading.VariablePointCloudLoader."""

    @pytest.fixture
    def dataset_size(self) -> int:
        return 50

    @pytest.fixture
    def dataset(self, request, dataset_size: int) -> MockDataset:
        dataset_kwargs = request.param if request is not None else {}
        return MockDataset(dataset_size, **dataset_kwargs)

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    @pytest.mark.parametrize("num_samples", [None, 10])
    def test_batch_size_specified(self, dataset: MockDataset, num_samples: Optional[int], dataset_size: int):

        batch_size = 2
        dataloader = VariablePointCloudLoader(dataset, ["points"], batch_size=batch_size, num_samples=num_samples)

        num_batches = 0

        for batch in dataloader:
            numpy.testing.assert_array_equal([0, 1], batch["batch_indices"].unique(sorted=True))
            assert batch_size == len(batch["point_cloud_sizes"])
            assert isinstance(batch["points"], torch.Tensor)
            assert len(batch["batch_indices"]) == len(batch["points"])

            assert isinstance(batch["dataset_id"], list)
            assert isinstance(batch["instance_size_ratios"], list)

            for key in ["dataset_id", "instance_size_ratios"]:
                assert len(batch["point_cloud_sizes"]) == len(batch[key])
            num_batches += 1

        if num_samples is None:
            assert math.ceil(dataset_size / batch_size) == num_batches
        else:
            assert math.ceil(num_samples / batch_size) == num_batches

    @pytest.mark.parametrize(
        "dataset, multiple_point_count_keys",
        [({"multiple_point_count_keys": True}, True), ({"multiple_point_count_keys": False}, False)],
        indirect=["dataset"],
    )
    @pytest.mark.parametrize("num_samples", [None, 10])
    def test_max_points_per_batch_specified(
        self, dataset: MockDataset, multiple_point_count_keys: bool, num_samples: Optional[int], dataset_size: int
    ):
        if multiple_point_count_keys:
            point_count_keys = ["points_0", "points_1"]
        else:
            point_count_keys = ["points"]

        max_points_per_batch = 16
        dataloader = VariablePointCloudLoader(
            dataset, point_count_keys, max_points_per_batch=max_points_per_batch, num_samples=num_samples
        )

        loaded_num_samples = 0

        for batch in dataloader:
            if multiple_point_count_keys:
                suffixes = ["_0", "_1"]
                batch_size = len(batch["point_cloud_sizes_0"])
            else:
                suffixes = [""]
                batch_size = len(batch["point_cloud_sizes"])
            loaded_num_samples += batch_size

            for suffix in suffixes:
                numpy.testing.assert_array_equal(
                    len(batch[f"point_cloud_sizes{suffix}"]), len(batch[f"batch_indices{suffix}"].unique(sorted=True))
                )
                assert (
                    len(batch[f"point_cloud_sizes{suffix}"]) == 1
                    or len(batch[f"points{suffix}"]) <= max_points_per_batch
                )
                assert len(batch[f"batch_indices{suffix}"]) == len(batch[f"points{suffix}"])
                assert len(batch["dataset_id"]) == batch_size
                assert len(batch["instance_size_ratios"]) == batch_size

        if num_samples is None:
            assert dataset_size == loaded_num_samples
        else:
            assert num_samples == loaded_num_samples

    @pytest.mark.parametrize("batch_size", [None, 2])
    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    @pytest.mark.parametrize("num_workers", [1, 2])
    def test_seeded_dataloading(self, batch_size: int, dataset: MockDataset, num_workers: int):
        max_points_per_batch = None if batch_size is not None else 16
        num_samples = 4
        seed = 1
        generator = torch.Generator()
        generator.manual_seed(seed)

        dataloader = VariablePointCloudLoader(
            dataset,
            ["points"],
            batch_size=batch_size,
            generator=generator,
            max_points_per_batch=max_points_per_batch,
            num_samples=num_samples,
            num_workers=num_workers,
        )

        batches_first_run = []

        for batch in dataloader:
            batches_first_run.append(batch)

        generator = torch.Generator()
        generator.manual_seed(seed)
        dataloader = VariablePointCloudLoader(
            dataset,
            ["points"],
            batch_size=batch_size,
            generator=generator,
            max_points_per_batch=max_points_per_batch,
            num_samples=num_samples,
            num_workers=num_workers,
        )

        batches_second_run = []

        for batch in dataloader:
            batches_second_run.append(batch)

        # test that two different runs with the same seed produce the same result
        for i, batch_first_run in enumerate(batches_first_run):
            numpy.testing.assert_array_equal(batch_first_run["point_indices"], batches_second_run[i]["point_indices"])

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    @pytest.mark.parametrize("seed", [None, 1])
    def test_multi_process_dataloading(self, dataset: MockDataset, seed: Optional[int]):
        batch_size = 2
        num_samples = 20
        generator: Optional[torch.Generator]
        if seed is not None:
            generator = torch.Generator()
            generator.manual_seed(seed)
        else:
            generator = None

        with mock.patch.object(MockDataset, "__getitem__", wraps=dataset.__getitem__) as patched_getitem:
            dataloader = VariablePointCloudLoader(
                dataset, ["points"], batch_size=batch_size, num_samples=num_samples, generator=generator
            )

            batches = []

            for batch in dataloader:
                batches.append(batch)

            point_indices_1 = batches[0]["point_indices"]
            point_indices_2 = batches[1]["point_indices"]

            sampled_indices = numpy.array([item[0] for item in patched_getitem.call_args_list])
            sampled_indices = sampled_indices.flatten()

        numpy.testing.assert_array_equal(numpy.arange(num_samples, dtype=numpy.int64), sampled_indices)
        assert not numpy.array_equal(point_indices_1, point_indices_2)

    @pytest.mark.parametrize(
        "dataset",
        [{"create_empty_batches": True}],
        indirect=["dataset"],
    )
    @pytest.mark.parametrize("num_samples", [None, 2])
    def test_empty_batch(self, dataset: MockDataset, num_samples: Optional[int]):
        dataloader = VariablePointCloudLoader(
            dataset,
            ["points"],
            batch_size=2,
            num_samples=num_samples,
        )
        batches = []

        for batch in dataloader:
            batches.append(batch)

        assert len(batches) == 0

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    def test_batch_size_and_max_points_per_batch_unspecified(self, dataset: MockDataset):
        with pytest.raises(ValueError):
            VariablePointCloudLoader(dataset, ["points"])

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    def test_batch_size_and_max_points_per_batch_both_specified(self, dataset: MockDataset):
        with pytest.raises(ValueError):
            VariablePointCloudLoader(dataset, ["points"], batch_size=2, max_points_per_batch=100)

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    def test_invalid_batch_size(self, dataset: MockDataset):
        with pytest.raises(ValueError):
            VariablePointCloudLoader(dataset, ["points"], batch_size=-1)

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    def test_invalid_max_points_per_batch(self, dataset: MockDataset):
        with pytest.raises(ValueError):
            VariablePointCloudLoader(dataset, ["points"], max_points_per_batch=-1)

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    def test_invalid_num_samples(self, dataset: MockDataset):
        with pytest.raises(ValueError):
            VariablePointCloudLoader(dataset, ["points"], batch_size=2, num_samples=-1)

    @pytest.mark.parametrize("dataset", [{}], indirect=["dataset"])
    def test_invalid_point_count_keys(self, dataset: MockDataset):
        with pytest.raises(ValueError):
            VariablePointCloudLoader(dataset, [], batch_size=2)
