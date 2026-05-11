"""Tests for pointtorch_dev.datasets.LearnFromAnyTreeDataModule."""

from pathlib import Path
import shutil
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from pointtorch_dev.datasets import LearnFromAnyTreeDataModule


class MockedDataModule:
    """Minimal data module mock used for testing."""

    file_id = "plot"
    statistics_data: List[Dict[str, object]] = []

    def __init__(self, *args, **kwargs):  # pylint: disable=unused-argument
        pass

    def file_paths(self, subset=None, downsampled=True):  # pylint: disable=unused-argument
        return []

    def file_ids(self, subset=None):  # pylint: disable=unused-argument
        return [self.file_id]

    def statistics(self, processing="preprocessed_downsampled"):  # pylint: disable=unused-argument
        return pd.DataFrame(self.statistics_data)


class MockedForInstanceV2DataModule(MockedDataModule):
    """Minimal mock of the FOR-instance V2 data module."""

    statistics_data = [
        {
            "File": "wood_leaf_train.laz",
            "Subset": "train",
            "Total": 10,
            "terrain": 2,
            "wood": 3,
            "leaf": 5,
            "Instances": 1,
        },
        {
            "File": "wood_leaf_test.laz",
            "Subset": "test",
            "Total": 7,
            "terrain": 1,
            "wood": 2,
            "leaf": 4,
            "Instances": 1,
        },
        {
            "File": "Total",
            "Subset": "",
            "Total": 17,
            "terrain": 3,
            "wood": 5,
            "leaf": 9,
            "Instances": 2,
        },
    ]


class MockedBenchmarkingDataModule(MockedDataModule):
    """Minimal mock of the benchmarking data module."""

    statistics_data = [
        {
            "File": "binary_train.laz",
            "Subset": "train",
            "Total": 8,
            "non-tree": 6,
            "tree": 2,
            "Instances": 1,
        },
        {
            "File": "binary_test.laz",
            "Subset": "test",
            "Total": 6,
            "non-tree": 1,
            "tree": 5,
            "Instances": 1,
        },
        {
            "File": "Total",
            "Subset": "",
            "Total": 14,
            "non-tree": 7,
            "tree": 7,
            "Instances": 2,
        },
    ]


class TestLearnFromAnyTreeDataModule:
    """Tests for pointtorch_dev.datasets.LearnFromAnyTreeDataModule."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestLearnFromAnyTreeDataModule")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def mocked_default_data_modules(self, monkeypatch):
        monkeypatch.setattr(
            "pointtorch_dev.datasets._learn_from_any_tree_data_module.ForInstanceV2DataModule",
            MockedForInstanceV2DataModule,
        )
        monkeypatch.setattr(
            "pointtorch_dev.datasets._learn_from_any_tree_data_module.BenchmarkingDataModule",
            MockedBenchmarkingDataModule,
        )

    def test_class_distribution(
        self,
        mocked_default_data_modules,  # pylint: disable=unused-argument
        unprocessed_dir: str,
        preprocessed_dir: str,
    ):
        data_module = LearnFromAnyTreeDataModule(unprocessed_dir, preprocessed_dir)

        class_distribution = data_module.class_distribution()

        np.testing.assert_array_equal(class_distribution, np.array([3, 5, 9], dtype=np.int64))

    @pytest.mark.parametrize("include_compatible_labeling_types", (True, False))
    def test_train_class_distributions(
        self,
        include_compatible_labeling_types: bool,
        mocked_default_data_modules,  # pylint: disable=unused-argument
        unprocessed_dir: str,
        preprocessed_dir: str,
    ):
        data_module = LearnFromAnyTreeDataModule(unprocessed_dir, preprocessed_dir)

        class_distributions = data_module.class_distributions(
            subset="train",
            include_compatible_labeling_types=include_compatible_labeling_types,
        )

        if include_compatible_labeling_types:
            np.testing.assert_array_equal(class_distributions["wood_leaf"], np.array([8, 3, 5], dtype=np.int64))
            np.testing.assert_array_equal(class_distributions["binary"], np.array([8, 10], dtype=np.int64))
        else:
            np.testing.assert_array_equal(class_distributions["wood_leaf"], np.array([2, 3, 5], dtype=np.int64))
            np.testing.assert_array_equal(class_distributions["binary"], np.array([6, 2], dtype=np.int64))

    def test_statistics(
        self,
        mocked_default_data_modules,  # pylint: disable=unused-argument
        unprocessed_dir: str,
        preprocessed_dir: str,
    ):
        data_module = LearnFromAnyTreeDataModule(unprocessed_dir, preprocessed_dir)

        stats = data_module.statistics()
        total_stats = stats[stats["File"] == "Total"].iloc[0]

        assert total_stats["Dataset"] == "Total"
        assert total_stats["Subset"] == ""
        assert total_stats["Total"] == 31
        assert total_stats["terrain"] == 3
        assert total_stats["wood"] == 5
        assert total_stats["leaf"] == 9
        assert total_stats["non-tree"] == 7
        assert total_stats["tree"] == 7
