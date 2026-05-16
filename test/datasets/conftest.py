"""Fixtures for testing pointtorch.datasets."""

import os
import shutil
import multiprocessing as mp

import numpy
import pandas
import pytest
from pytest_httpserver import HTTPServer
import werkzeug

from pointtorch import PointCloud
from pointtorch_dev.datasets import ForInstanceV1DataModule

__all__ = [
    "fixture_unprocessed_dir",
    "fixture_preprocessed_dir",
    "fixture_split_metadata",
    "fixture_point_cloud",
    "fixture_zip_file_path",
    "fixture_file_server",
    "fixture_for_instance_data_module",
]


# Spawn start method (multiprocessing) is required for pytest to prevent deadlocks
@pytest.fixture(scope="session", autouse=True)
def set_spawn_start_method():
    try:
        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass


@pytest.fixture(name="unprocessed_dir")
def fixture_unprocessed_dir(cache_dir: str) -> str:
    return os.path.join(cache_dir, "unprocessed")


@pytest.fixture(name="preprocessed_dir")
def fixture_preprocessed_dir(cache_dir: str) -> str:
    return os.path.join(cache_dir, "preprocessed")


@pytest.fixture(name="split_metadata")
def fixture_split_metadata() -> pandas.DataFrame:
    return pandas.DataFrame(
        [
            {"path": "subset1/file_1.laz", "folder": "subset1", "split": "dev"},
            {"path": "subset1/file_2.laz", "folder": "subset1", "split": "test"},
            {"path": "subset2/file_1.laz", "folder": "subset2", "split": "dev"},
            {"path": "subset2/file_2.laz", "folder": "subset2", "split": "dev"},
            {"path": "subset2/file_3.laz", "folder": "subset2", "split": "test"},
        ]
    )


@pytest.fixture(name="point_cloud")
def fixture_point_cloud(request) -> PointCloud:
    point_cloud = PointCloud(
        numpy.array(
            [
                [0.5, 0, 0, 1, 0, 0],  # unclassified
                [0, 0, 0, 2, 1, 0],
                [5, 0, 0, 5, 4, 1],
                [5, 0.5, 0, 5, 5, 1],
                [0, 10, 0, 5, 6, 2],
                [5, 8, 1, 5, 0, 0],  # unclassified
                [0.5, 10, 0, 5, 4, 2],
                [5, 10, 0, 5, 4, 4],
                [5, 10, 0, 5, 4, 4],
                [2, 10, 0, 5, 4, 0],  # tree point without instance ID
                [3, 10, 0, 5, 5, 0],  # tree point without instance ID
                [4, 10, 0, 5, 6, 0],  # tree point without instance ID
            ]
        ),
        columns=["x", "y", "z", "intensity", "classification", "treeID"],
    )

    point_cloud["classification"] = point_cloud["classification"].astype(numpy.int64)
    point_cloud["treeID"] = point_cloud["treeID"].astype(numpy.int64)

    remap_classes = getattr(request, "param", {}).get("remap_classes", {})

    updated_point_cloud = point_cloud.copy()
    for class_id, new_class_id in remap_classes.items():
        updated_point_cloud.loc[point_cloud["classification"] == class_id, "classification"] = new_class_id

    rename_columns = getattr(request, "param", {}).get("rename_columns", {})
    updated_point_cloud.rename(rename_columns, axis=1, inplace=True)

    add_columns = getattr(request, "param", {}).get("add_columns", {})
    for column_name, column in add_columns.items():
        updated_point_cloud[column_name] = column

    return updated_point_cloud


@pytest.fixture(name="zip_file_path")
def fixture_zip_file_path(cache_dir: str, point_cloud: PointCloud, split_metadata: pandas.DataFrame):
    zip_dir = os.path.join(cache_dir, "zip-contents")
    os.makedirs(zip_dir, exist_ok=True)

    split_metadata.to_csv(os.path.join(zip_dir, "data_split_metadata.csv"), index=False)

    for _, file in split_metadata.iterrows():
        file_path = os.path.join(zip_dir, file["path"])
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        point_cloud.to(file_path)

    zip_file_path = os.path.join(cache_dir, "test.zip")
    shutil.make_archive(zip_file_path.rstrip(".zip"), "zip", zip_dir)
    yield zip_file_path


@pytest.fixture(name="file_server")
def fixture_file_server(zip_file_path: str, httpserver: HTTPServer):
    def send_zip_file(request: werkzeug.Request) -> werkzeug.Response:
        return werkzeug.utils.send_file(zip_file_path, request.environ, mimetype="application/zip", as_attachment=True)

    httpserver.expect_request("/dataset.zip", method="GET").respond_with_handler(send_zip_file)

    yield httpserver

    httpserver.clear()


@pytest.fixture(name="for_instance_data_module")
def fixture_for_instance_data_module(
    request, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer
) -> ForInstanceV1DataModule:
    data_module_kwargs = getattr(request, "param", {}).copy()
    if "buffer_width" not in data_module_kwargs:
        data_module_kwargs["buffer_width"] = 0.5

    data_module = ForInstanceV1DataModule(
        unprocessed_dir,
        preprocessed_dir,
        url=file_server.url_for("/dataset.zip"),
        **data_module_kwargs,
    )

    return data_module
