"""Mock dataloader."""

__all__ = ["DummyTreesDataloader", "HeterogeneousLabelsDataloader", "PassthroughDataloader"]

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import numpy.typing as npt
from pointtorch import PointCloud
from pointtorch.operations.numpy import voxel_downsampling
import torch

from ._generate_data import generate_test_point_cloud


class DummyTreesDataloader:  # pylint: disable=too-many-instance-attributes
    """Mock dataloader that provides a dummy tree dataset."""

    def __init__(  # pylint: disable=too-many-statements, too-many-locals
        self,
        device: str,
        intensity: bool,
        classification_as_feature: bool = False,
        instance_target_as_feature: bool = False,
        add_buffer: bool = True,
        output_folder: Optional[Path] = None,
        voxel_size: Optional[float] = 0.1,
    ):
        self._device = device
        self._intensity = intensity
        self._classification_as_feature = classification_as_feature
        self._instance_target_as_feature = instance_target_as_feature
        self._add_buffer = add_buffer
        self._voxel_size = voxel_size

        self._trees = [
            (
                [
                    {"x": 2.05, "y": 2.05, "trunk_height": 3, "trunk_radius": 0.15, "crown_width": 2},
                    {"x": 5.65, "y": 5.65, "trunk_height": 3.5, "trunk_radius": 0.25, "crown_width": 3},
                ],
                False,
            ),
            (
                [
                    {"x": 2.05, "y": 3.05, "trunk_height": 5, "trunk_radius": 0.15, "crown_width": 2},
                    {"x": 5.65, "y": 6.65, "trunk_height": 5.5, "trunk_radius": 0.5, "crown_width": 3},
                    {"x": 0.85, "y": 1.05, "trunk_height": 1.5, "trunk_radius": 0.05, "crown_width": 1},
                    {"x": 1.65, "y": 2.05, "trunk_height": 2.2, "trunk_radius": 0.07, "crown_width": 1},
                ],
                True,
            ),
            (
                [
                    {"x": 2.55, "y": 3.05, "trunk_height": 5, "trunk_radius": 0.22, "crown_width": 1.7},
                    {"x": 7.65, "y": 8.05, "trunk_height": 2.5, "trunk_radius": 0.1, "crown_width": 3.7},
                ],
                False,
            ),
            (
                [
                    {"x": 1, "y": 1, "trunk_height": 3, "trunk_radius": 0.1, "crown_width": 1},
                ],
                True,
            ),
            (
                [
                    {"x": 1.1, "y": 1.2, "trunk_height": 4, "trunk_radius": 0.08, "crown_width": 1.2},
                ],
                True,
            ),
        ]
        self._tiles = []
        self._point_indices: List[np.NDArray] = []
        self._is_in_center: List[np.NDArray] = []
        self._dataset_sizes = {}
        self._dataset_idx = {}
        self._class_distribution = np.zeros(3, dtype=np.int64)
        self._file_paths = []
        tile_idx = 0
        for idx, (trees, split_dataset) in enumerate(self._trees):
            dataset = generate_test_point_cloud(trees, point_spacing=voxel_size)

            xyz, classification, instance_ids, instance_offsets, intensities, class_to_id, id_to_class = dataset

            self._dataset_sizes[f"test_{idx}"] = len(xyz)

            if self._voxel_size is not None:
                is_in_downsampled = np.zeros(len(xyz), dtype=bool)
                _, selected_indices, voxel_index = voxel_downsampling(xyz, voxel_size=self._voxel_size)
                is_in_downsampled[selected_indices] = True
            else:
                is_in_downsampled = np.ones(len(xyz), dtype=bool)
                voxel_index = np.arange(len(xyz), dtype=np.int64)

            for class_id in range(3):
                self._class_distribution[class_id] += (classification == class_id).sum()

            if output_folder is not None:
                output_folder.mkdir(exist_ok=True, parents=True)
                point_cloud = PointCloud(
                    np.column_stack([xyz, intensities, classification, instance_ids, is_in_downsampled, voxel_index]),
                    columns=[
                        "x",
                        "y",
                        "z",
                        "intensity",
                        "classification",
                        "instance_id",
                        "is_in_downsampled",
                        "voxel_index",
                    ],
                )
                point_cloud["is_in_downsampled"] = point_cloud["is_in_downsampled"].astype(bool)
                for column in ["classification", "instance_id", "voxel_index"]:
                    point_cloud[column] = point_cloud[column].astype(np.int64)
                output_file_path = output_folder / f"test_{idx}.h5"
                point_cloud.to(output_file_path)
                self._file_paths.append(output_file_path)

            if split_dataset:
                indices = np.arange(len(xyz), dtype=np.int64)
                width_x = xyz[:, 0].max() - xyz[:, 1].min()
                split_border_1 = width_x * (0.7 if self._add_buffer else 0.5)
                split_border_2 = width_x * (0.3 if self._add_buffer else 0.5)

                split_masks = [xyz[:, 0] <= split_border_1, xyz[:, 0] > split_border_2]
                center_masks = [xyz[:, 0] <= width_x * 0.5, xyz[:, 0] > width_x * 0.5]

                for mask, is_in_center in zip(split_masks, center_masks):
                    instance_size_ratios = {}

                    for instance_id in np.unique(instance_ids[mask]):
                        instance_size_ratios[instance_id] = (instance_ids[mask] == instance_id).sum() / (
                            instance_ids == instance_id
                        ).sum()

                    self._tiles.append(
                        (
                            xyz[mask],
                            classification[mask],
                            instance_ids[mask],
                            instance_offsets[mask],
                            intensities[mask],
                            is_in_downsampled[mask],
                            voxel_index[mask],
                            instance_size_ratios,
                            class_to_id,
                            id_to_class,
                        )
                    )
                    self._is_in_center.append(is_in_center[mask])
                    self._point_indices.append(indices[mask])
                    self._dataset_idx[tile_idx] = idx
                    tile_idx += 1
            else:
                instance_size_ratios = {instance_id: 1.0 for instance_id in np.unique(instance_ids)}
                self._tiles.append(
                    (
                        xyz,
                        classification,
                        instance_ids,
                        instance_offsets,
                        intensities,
                        is_in_downsampled,
                        voxel_index,
                        instance_size_ratios,
                        class_to_id,
                        id_to_class,
                    )
                )
                self._point_indices.append(np.arange(len(xyz), dtype=np.int64))
                self._is_in_center.append(np.ones(len(xyz), dtype=bool))
                self._dataset_idx[tile_idx] = idx
                tile_idx += 1

        self._batch_idx = 0
        self._num_batches = len(self._trees) - 1
        self._id_to_class = self._tiles[0][-1]
        self._seed = 0

    def file_paths(self) -> List[str]:
        return self._file_paths

    def id_to_class(self) -> Dict[int, str]:
        return self._id_to_class

    def class_distribution(self) -> npt.NDArray:
        return self._class_distribution

    def dataset_size(self, dataset_id: str) -> Optional[int]:
        return self._dataset_sizes.get(dataset_id)

    def set_seed(self, seed: int) -> None:
        self._seed = seed

    def __iter__(self):
        self._batch_idx = 0
        return self

    def __next__(self) -> Dict[str, npt.NDArray]:  # pylint: disable=too-many-locals, too-many-branches
        if self._batch_idx >= self._num_batches:
            raise StopIteration

        tile_indices = []
        if self._batch_idx == 0:
            tile_indices = [0, 1]
        elif self._batch_idx == 1:
            tile_indices = [2, 3]
        elif self._batch_idx == 2:
            tile_indices = [4, 6]
        elif self._batch_idx == 3:
            tile_indices = [5, 7]
        tiles = []

        for batch_idx, tile_idx in enumerate(tile_indices):
            (
                xyz,
                classification,
                instance_ids,
                instance_offsets,
                intensities,
                is_in_downsampled,
                voxel_index,
                instance_size_ratios,
                _,
                _,
            ) = self._tiles[tile_idx]
            indices = self._point_indices[tile_idx]

            points = np.column_stack([xyz, intensities]) if self._intensity else xyz

            if self._classification_as_feature:
                points = np.column_stack([points, classification])
            if self._instance_target_as_feature:
                points = np.column_stack([points, instance_ids])

            is_in_center = self._is_in_center[tile_idx]
            is_in_overlap = ~is_in_center

            selected_indices = np.flatnonzero(is_in_downsampled)

            not_selected_indices = np.setdiff1d(np.arange(len(xyz), dtype=np.int64), selected_indices)
            not_selected_indices = not_selected_indices[np.logical_not(is_in_overlap[not_selected_indices])]

            is_last_tile_of_dataset = (tile_idx == len(self._dataset_idx) - 1) or (
                self._dataset_idx[tile_idx + 1] != self._dataset_idx[tile_idx]
            )

            tiles.append(
                {
                    "dataset_id": f"test_{int(self._dataset_idx[tile_idx])}",
                    "point_cloud_sizes": np.array([len(selected_indices)], dtype=np.int64),
                    "point_cloud_sizes_not_selected": np.array([len(not_selected_indices)], dtype=np.int64),
                    "batch_indices": np.full(len(selected_indices), fill_value=batch_idx, dtype=np.int64),
                    "batch_indices_not_selected": np.full(
                        len(not_selected_indices), fill_value=batch_idx, dtype=np.int64
                    ),
                    "points": points[selected_indices],
                    "points_not_selected": points[not_selected_indices],
                    "tile_center": xyz.mean(axis=0),
                    "indices": indices[selected_indices],
                    "indices_not_selected": indices[not_selected_indices],
                    "downsampled_indices": voxel_index[selected_indices],
                    "is_in_center": is_in_center[selected_indices],
                    "is_in_center_not_selected": is_in_center[not_selected_indices],
                    "is_in_overlap": is_in_overlap[selected_indices],
                    "is_in_overlap_not_selected": is_in_overlap[not_selected_indices],
                    "is_in_buffer": is_in_overlap[selected_indices],
                    "is_in_buffer_not_selected": is_in_overlap[not_selected_indices],
                    "semantic_segmentation_target": classification[selected_indices],
                    "semantic_segmentation_target_not_selected": classification[not_selected_indices],
                    "instance_segmentation_target": instance_ids[selected_indices],
                    "instance_segmentation_target_not_selected": instance_ids[not_selected_indices],
                    "instance_segmentation_offset_target": instance_offsets[selected_indices],
                    "instance_segmentation_offset_target_not_selected": instance_offsets[not_selected_indices],
                    "instance_size_ratios": instance_size_ratios,
                    "is_last_tile_of_dataset": np.array([is_last_tile_of_dataset]),
                }
            )

        batch = {}
        for key in tiles[0].keys():
            if key in ["dataset_id", "instance_size_ratios"]:
                batch[key] = [tile[key] for tile in tiles]
            else:
                batch[key] = torch.tensor(np.concatenate([tile[key] for tile in tiles]), device=self._device)

        self._batch_idx += 1

        return batch


class PassthroughDataloader:
    """Mock dataloader that passes through the provided list of batches."""

    def __init__(self, batch_data: List[Dict[str, Any]], id_to_class: Dict[int, str], device: str):
        self._data = batch_data
        self._id_to_class = id_to_class
        self._device = device
        self._counter = 0
        self._class_distribution = np.zeros(len(id_to_class), dtype=np.int64)
        self._dataset_sizes = {}
        self._compute_dataset_statistics()

    def _compute_dataset_statistics(self):

        for batch in self._data:
            for batch_idx, dataset_id in enumerate(batch["dataset_id"]):
                if dataset_id not in self._dataset_sizes:
                    self._dataset_sizes[dataset_id] = 0

                self._dataset_sizes[dataset_id] += batch["point_cloud_sizes"][batch_idx]
                self._dataset_sizes[dataset_id] += batch["point_cloud_sizes_not_selected"][batch_idx]

        for batch in self._data:
            if isinstance(batch["semantic_segmentation_target"], torch.Tensor):
                semantic_segmentation_target = batch["semantic_segmentation_target"].cpu().numpy()
            else:
                semantic_segmentation_target = batch["semantic_segmentation_target"]

            if isinstance(batch["semantic_segmentation_target_not_selected"], torch.Tensor):
                semantic_segmentation_target_not_selected = (
                    batch["semantic_segmentation_target_not_selected"].cpu().numpy()
                )
            else:
                semantic_segmentation_target_not_selected = batch["semantic_segmentation_target_not_selected"]

            self._class_distribution += np.bincount(
                semantic_segmentation_target, minlength=len(self._class_distribution)
            )
            self._class_distribution += np.bincount(
                semantic_segmentation_target_not_selected, minlength=len(self._class_distribution)
            )

    def id_to_class(self) -> Dict[int, str]:
        return self._id_to_class

    def class_distribution(self) -> npt.NDArray:
        return self._class_distribution

    def dataset_size(self, dataset_id: str) -> Optional[int]:
        return self._dataset_sizes.get(dataset_id, None)

    def __iter__(self):
        self._counter = 0
        return self

    def __next__(self) -> Dict[str, npt.NDArray]:
        if self._counter >= len(self._data):
            raise StopIteration

        batch = self._data[self._counter]
        self._counter += 1

        for key, value in batch.items():
            if isinstance(value, np.ndarray):
                batch[key] = torch.from_numpy(value).to(self._device)

        return batch


class HeterogeneousLabelsDataloader(PassthroughDataloader):
    """Mock dataloader with one detailed-labeled and one binary-labeled point cloud."""

    def __init__(
        self,
        device: str,
        instance_segmentation_target: Optional[torch.Tensor] = None,
        instance_size_ratios: Optional[List[Dict[int, float]]] = None,
    ):
        self._device = device
        if instance_segmentation_target is None:
            instance_segmentation_target = torch.full((7,), fill_value=-1, dtype=torch.long, device=device)
        if instance_size_ratios is None:
            instance_size_ratios = [{}, {}]

        self._instance_segmentation_target = instance_segmentation_target.cpu().numpy()

        id_to_class = {0: "terrain", 1: "stem", 2: "crown"}

        super().__init__(
            [self._batch_data(instance_segmentation_target, instance_size_ratios)],
            id_to_class,
            device,
        )

    def labeling_types(self) -> Dict[str, str]:
        return {"detailed_dataset": "detailed", "binary_dataset": "binary"}

    def class_distribution_per_labeling_type(self) -> Dict[str, npt.NDArray]:
        return {
            "detailed": np.array([2, 1, 1], dtype=np.int64),
            "binary": np.array([2, 1], dtype=np.int64),
        }

    def class_distribution(self) -> npt.NDArray:
        return self.class_distribution_per_labeling_type()["detailed"]

    def class_aggregation_per_labeling_type(self) -> Dict[str, Dict[str, List[str]]]:
        return {
            "detailed": {"terrain": ["terrain"], "stem": ["stem"], "crown": ["crown"]},
            "binary": {"terrain": ["terrain"], "tree": ["stem", "crown"]},
        }

    def class_to_id_per_labeling_type(self) -> Dict[str, Dict[str, int]]:
        return {
            "detailed": {"terrain": 0, "stem": 1, "crown": 2},
            "binary": {"terrain": 0, "tree": 1},
        }

    def expected_remapped_binary_target(self) -> npt.NDArray:
        return np.array([0, -1, 0], dtype=np.int64)

    def point_clouds(self) -> List[PointCloud]:
        """
        Returns the full-resolution point clouds from which the batch is created. They are needed by the model to
        initialize its state arrays during validation.
        """

        detailed_point_cloud = PointCloud(
            [
                [0.00, 0.00, 0.00],
                [0.03, 0.00, 0.00],
                [0.06, 0.00, 0.00],
                [0.09, 0.00, 0.00],
            ],
            columns=["x", "y", "z"],
        )
        detailed_point_cloud["semantic_segmentation_target"] = [0, 1, 2, 1]
        detailed_point_cloud["instance_segmentation_target"] = self._instance_segmentation_target[:4]
        detailed_point_cloud["voxel_index"] = np.arange(len(detailed_point_cloud), dtype=np.int64)
        detailed_point_cloud["is_in_downsampled"] = True
        detailed_point_cloud.identifier = "detailed_dataset"

        binary_point_cloud = PointCloud(
            [
                [0.00, 0.03, 0.00],
                [0.03, 0.03, 0.00],
                [0.06, 0.03, 0.00],
            ],
            columns=["x", "y", "z"],
        )
        binary_point_cloud["semantic_segmentation_target"] = [0, 1, 0]
        binary_point_cloud["instance_segmentation_target"] = self._instance_segmentation_target[4:]
        binary_point_cloud["voxel_index"] = np.arange(len(binary_point_cloud), dtype=np.int64)
        binary_point_cloud["is_in_downsampled"] = True
        binary_point_cloud.identifier = "binary_dataset"
        return [detailed_point_cloud, binary_point_cloud]

    def _batch_data(
        self, instance_segmentation_target: torch.Tensor, instance_size_ratios: List[Dict[int, float]]
    ) -> Dict[str, Any]:
        return {
            "points": torch.tensor(
                [
                    [0.00, 0.00, 0.00],
                    [0.03, 0.00, 0.00],
                    [0.06, 0.00, 0.00],
                    [0.09, 0.00, 0.00],
                    [0.00, 0.03, 0.00],
                    [0.03, 0.03, 0.00],
                    [0.06, 0.03, 0.00],
                ],
                dtype=torch.float,
                device=self._device,
            ),
            "points_not_selected": torch.empty((0, 3), dtype=torch.float, device=self._device),
            "batch_indices": torch.tensor([0, 0, 0, 0, 1, 1, 1], dtype=torch.long, device=self._device),
            "batch_indices_not_selected": torch.empty((0,), dtype=torch.long, device=self._device),
            "point_cloud_sizes": torch.tensor([4, 3], dtype=torch.long, device=self._device),
            "point_cloud_sizes_not_selected": torch.tensor([0, 0], dtype=torch.long, device=self._device),
            "dataset_id": ["detailed_dataset", "binary_dataset"],
            "tile_center": torch.tensor([[0.045, 0.0, 0.0], [0.03, 0.03, 0.0]], dtype=torch.float, device=self._device),
            "semantic_segmentation_target": torch.tensor([0, 1, 2, 1, 0, 1, 0], dtype=torch.long, device=self._device),
            "semantic_segmentation_target_not_selected": torch.empty((0,), dtype=torch.long, device=self._device),
            "instance_segmentation_target": instance_segmentation_target,
            "instance_segmentation_target_not_selected": torch.empty((0,), dtype=torch.long, device=self._device),
            "instance_size_ratios": instance_size_ratios,
            "indices": torch.tensor([0, 1, 2, 3, 0, 1, 2], dtype=torch.long, device=self._device),
            "indices_not_selected": torch.empty((0,), dtype=torch.long, device=self._device),
            "downsampled_indices": torch.tensor([0, 1, 2, 3, 0, 1, 2], dtype=torch.long, device=self._device),
            "downsampled_indices_not_selected": torch.empty((0,), dtype=torch.long, device=self._device),
            "is_in_center": torch.ones((7,), dtype=torch.bool, device=self._device),
            "is_in_center_not_selected": torch.empty((0,), dtype=torch.bool, device=self._device),
            "is_in_overlap": torch.zeros((7,), dtype=torch.bool, device=self._device),
            "is_in_overlap_not_selected": torch.empty((0,), dtype=torch.bool, device=self._device),
            "is_in_buffer": torch.zeros((7,), dtype=torch.bool, device=self._device),
            "is_in_buffer_not_selected": torch.empty((0,), dtype=torch.bool, device=self._device),
            "is_last_tile_of_dataset": torch.tensor([True, True], dtype=torch.bool, device=self._device),
        }
