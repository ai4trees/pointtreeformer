"""
Variant of the base model that upsamples predictions tile-wise before tile merging.
"""

# pylint: disable=duplicate-code

__all__ = [
    "TileUpsamplingBaseModel",
    "Oneformer3DTileUpsampling",
    "PointGroupTileUpsampling",
    "SemanticSegmentationModelTileUpsampling",
]

from typing import Any, Dict, List, Literal, Optional, Union, cast

import numpy as np
from scipy.spatial import KDTree
import torch

from ._base_model import BaseModel
from ._one_former_3d import Oneformer3D
from ._point_group import PointGroup
from ._semantic_segmentation_model import SemanticSegmentationModel


class TileUpsamplingBaseModel(BaseModel):
    """
    Variant of :code:`BaseModel` that upsamples the predictions of each tile to the full resolution before tile merging
    instead of upsampling the merged predictions of the entire point cloud after all tiles have been processed. For each
    tile, the points not selected as model input receive the prediction of their nearest selected point in the same
    tile, and tile merging is then performed on the full-resolution point cloud.

    All other behavior is inherited from :code:`BaseModel`. To use this variant with a concrete model, the model
    class has to be listed before this class in the base classes (e.g., :code:`class X(Oneformer3D,
    TileUpsamplingBaseModel)`), so that model-specific overrides of :code:`_store_predictions` still run on top of the
    tile-wise upsampling logic.

    The data loader must return full-resolution tiles, i.e., it must be created from the full-resolution point cloud
    files with :code:`mask_column="is_in_downsampled"`.
    """

    def _initialize_state(
        self,
        dataset_partition: Literal["train", "val", "test", "predict"],
        dataset_id: str,
        full_resolution_dataset_size: int,
        downsampled_dataset_size: Optional[int] = None,
    ) -> None:
        """
        Initializes state arrays and dictionaries for storing the predictions and targets of the model for the point
        cloud that is processed next. In contrast to :code:`BaseModel`, all state arrays are initialized at the full
        resolution since predictions are upsampled before tile merging.

        Args:
            dataset_partition: Subset the point cloud to be processed belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            dataset_id: Unique identifier of the point cloud to be processed.
            full_resolution_dataset_size: Number of points in the full-resolution point cloud to be processed.
            downsampled_dataset_size: Number of points in the corresponding downsampled point cloud. Only used to check
                that the data loader returns full-resolution tiles in the predict stage.

        Raises:
            ValueError: If the data loader returns downsampled tiles in the predict stage.
        """

        if (
            dataset_partition == "predict"
            and downsampled_dataset_size is not None
            and downsampled_dataset_size != full_resolution_dataset_size
        ):
            raise ValueError(
                f"Tile-wise upsampling requires the data loader to return full-resolution tiles, but the data loader "
                f"provides {downsampled_dataset_size} points for point cloud {dataset_id}, which has "
                f"{full_resolution_dataset_size} points."
            )

        super()._initialize_state(dataset_partition, dataset_id, full_resolution_dataset_size)

    def prepare_predictions_for_merging(
        self, batch: Dict[str, Any], dataset_partition: Literal["train", "val", "test", "predict"]
    ) -> Dict[str, Union[List[torch.Tensor], List[str]]]:
        """
        Interpolates the predictions for points not selected as model input and concatenates the corresponding target
        tensors of selected and non-selected points.

        Args:
            batch: Batch containing the predictions to interpolate.
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.

        Returns:
            Dictionary containing one list entry per batch item. Each tensor contains values for both selected points
            (i.e., points that were input to the model) and non-selected points (i.e., points that were discarded during
            point cloud subsampling and not input to the model), which are concatenated. Prediction state arrays are
            set to the value of the nearest selected point for non-selected points. Since all values are already in
            full resolution, the keys with suffix :code:`"_full"` expected by
            :code:`save_tile_merging_intermediate_results` refer to the same values as the keys without suffix.
        """

        output_batch = {"dataset_id": batch["dataset_id"], "tile_center": batch["tile_center"]}
        if "is_last_tile_of_dataset" in batch:
            output_batch["is_last_tile_of_dataset"] = batch["is_last_tile_of_dataset"]

        interpolate_keys = []
        concatenate_keys = ["is_in_center", "indices"]
        for key in ["is_in_overlap", "is_in_buffer", "instance_is_swapped"]:
            if key in batch:
                concatenate_keys.append(key)

        for key, config in self._state_array_config.items():
            if config["is_target"]:
                if dataset_partition != "predict":
                    concatenate_keys.append(key)
            else:
                interpolate_keys.append(key)

        output_batch.update(
            **self.interpolate_labels(
                batch,
                interpolate_keys,
                batch["points"][:, :3],
                batch["points_not_selected"][:, :3],
                batch["batch_indices"],
                batch["batch_indices_not_selected"],
                batch["point_cloud_sizes"],
                batch["point_cloud_sizes_not_selected"],
            )
        )

        for key in concatenate_keys:
            values_split = batch[key].split(batch["point_cloud_sizes"].tolist())
            values_not_selected_split = batch[f"{key}_not_selected"].split(
                batch["point_cloud_sizes_not_selected"].tolist()
            )
            output_batch[key] = [
                torch.concatenate([val_1, val_2]) for (val_1, val_2) in zip(values_split, values_not_selected_split)
            ]
            output_batch[f"{key}_full"] = output_batch[key]

        for key in self._state_dict_config:
            # some state dictionaries only hold internal tile merging state and have no per-tile model output
            if key in batch:
                output_batch[key] = batch[key]

        return output_batch

    def _store_predictions(  # pylint: disable=too-many-locals
        self,
        batch_interpolated: Dict[str, Union[List[str], List[torch.Tensor]]],
        dataset_partition: Literal["train", "val", "test", "predict"],
        batch_idx: int,
    ) -> None:
        """
        Merges the full-resolution predictions and targets for the point cloud tiles in the current batch with those for
        the previously processed point cloud tiles and stores them in the corresponding state arrays.

        Args:
            batch_interpolated: Batch for which the predictions and targets are to be stored.
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            batch_idx: Index of the input batch.
        """

        for i, dataset_id in enumerate(cast(List[str], batch_interpolated["dataset_id"])):
            point_indices = cast(torch.Tensor, batch_interpolated["indices"][i]).detach().cpu().numpy()
            is_in_center = cast(torch.Tensor, batch_interpolated["is_in_center"][i]).detach().cpu().numpy()
            is_in_overlap_with_previous_tiles = self._has_prediction[dataset_partition][dataset_id][
                point_indices
            ].copy()
            self._has_prediction[dataset_partition][dataset_id][point_indices] = True
            self._has_prediction_in_center[dataset_partition][dataset_id][point_indices[is_in_center]] = True
            self.prediction_finished[dataset_partition][dataset_id] = cast(
                bool,
                cast(torch.Tensor, batch_interpolated["is_last_tile_of_dataset"][i]).item(),
            )

            extra_state_arrays = {}
            extra_state_dicts = {}
            for key in self._tile_merger.additional_state_arrays():
                extra_state_arrays[key] = getattr(self, f"state_array_{key}")[dataset_partition][dataset_id]
            for key in self._tile_merger.additional_state_dicts():
                extra_state_dicts[key] = getattr(self, f"state_dict_{key}")[dataset_partition][dataset_id]

            tile_dict = {key: val[i] for key, val in batch_interpolated.items()}
            for key, config in self._state_array_config.items():
                if dataset_partition == "predict" and config["is_target"]:
                    continue

                state_array = getattr(self, f"state_array_{key}")

                if config["is_target"]:
                    # same as in BaseModel, targets are not merged by the tile merger but the targets of all tile points
                    # are written directly, since each point has the same target in all tiles that contain it
                    targets = cast(torch.Tensor, tile_dict[key]).detach().cpu().numpy()
                    state_array[dataset_partition][dataset_id][point_indices] = targets
                    continue

                # same as in BaseModel, predictions are only considered to overlap where previous tiles already
                # produced predictions
                state_tile_dict = tile_dict
                if "is_in_overlap" in tile_dict:
                    state_tile_dict = tile_dict.copy()
                    state_tile_dict["is_in_overlap"] = torch.from_numpy(is_in_overlap_with_previous_tiles).to(
                        cast(torch.Tensor, tile_dict["is_in_overlap"]).device
                    )

                with self._profiler.profile("tile_merging"):
                    state_array[dataset_partition][dataset_id] = self._tile_merger(
                        key,
                        state_array[dataset_partition][dataset_id],
                        state_tile_dict,
                        extra_state_arrays=extra_state_arrays,
                        extra_state_dicts=extra_state_dicts,
                    )

            self.save_tile_merging_intermediate_results(tile_dict, dataset_partition, dataset_id, batch_idx, i)

    def _upsample_predictions_to_full_resolution(
        self, dataset_partition: Literal["train", "val", "test", "predict"], dataset_id: str
    ) -> None:
        """
        Since predictions are already upsampled tile-wise, the merged predictions only need to be completed for points
        that were not contained in any processed tile. This can happen when tiles whose selected points are all
        discarded during downsampling are skipped by the data loader. Such points are assigned the prediction of their
        nearest neighboring point that has a prediction.

        Raises:
            ValueError: If no point of the point cloud has a prediction.
        """

        if self._prediction_is_upsampled[dataset_partition][dataset_id]:
            return

        has_prediction = self._has_prediction[dataset_partition][dataset_id]
        missing_indices = np.flatnonzero(~has_prediction)

        if missing_indices.size > 0:
            with self._profiler.profile("upsample_predictions"):
                predicted_indices = np.flatnonzero(has_prediction)

                if predicted_indices.size == 0:
                    raise ValueError("Cannot upsample predictions: no predicted points available.")

                xyz = self.load_point_cloud(dataset_partition, dataset_id).xyz()
                kd_tree = KDTree(xyz[predicted_indices])
                _, neighbor_indices = kd_tree.query(xyz[missing_indices], k=1, workers=-1)

                source_prediction_indices = np.arange(len(has_prediction), dtype=np.int64)
                source_prediction_indices[missing_indices] = predicted_indices[
                    np.asarray(neighbor_indices, dtype=np.intp).reshape(-1)
                ]

                for key, config in self._state_array_config.items():
                    if config["is_target"]:
                        continue

                    state_array_dict = getattr(self, f"state_array_{key}")[dataset_partition]
                    state_array_dict[dataset_id] = state_array_dict[dataset_id][source_prediction_indices]

        self._prediction_is_upsampled[dataset_partition][dataset_id] = True


class Oneformer3DTileUpsampling(Oneformer3D, TileUpsamplingBaseModel):  # pylint: disable=too-many-ancestors
    """:code:`Oneformer3D` model that uses tile-wise upsampling as implemented in :code:`TileUpsamplingBaseModel`."""


class PointGroupTileUpsampling(PointGroup, TileUpsamplingBaseModel):  # pylint: disable=too-many-ancestors
    """:code:`PointGroup` model that uses tile-wise upsampling as implemented in :code:`TileUpsamplingBaseModel`."""


class SemanticSegmentationModelTileUpsampling(
    SemanticSegmentationModel, TileUpsamplingBaseModel
):  # pylint: disable=too-many-ancestors
    """
    :code:`SemanticSegmentationModel` that uses tile-wise upsampling as implemented in
    :code:`TileUpsamplingBaseModel`.
    """
