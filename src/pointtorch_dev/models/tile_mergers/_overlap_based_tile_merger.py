"""Overlap-based tile merger class."""

__all__ = ["OverlapBasedTileMerger"]

from typing import Dict, Literal, Union, Optional, Any
import numpy.typing as npt
import torch

from pointtorch_dev.dataloading import overlap_based_tile_merging
from ._default_tile_merger import DefaultTileMerger


class OverlapBasedTileMerger(DefaultTileMerger):
    """
    Tile merger class that uses an overlap-based approach to merge instances.

    Args:
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Must be either zero or
            a negative number. Defaults to `-1`.
        merging_criterion: Criterion that should be used to decide whether to merge two instances: :code:`"iou"`: the
            intersection over union of two instances is considered | :code:`"overlap_smaller"`: the overlap with the
            smaller of the two instances is considered. Defaults to :code:`"overlap_smaller"`.
        merging_threshold: Threshold value for the minimum overlap of instances at which the instances are merged.
            Defaults to `0.1`.
        compute_overlap_only_for_overlapping_area: Whether the overlap between instances should be computed only for the
            area in which the point cloud tile overlaps with the existing predictions (instead of for the entire point
            cloud). Defaults to :code:`True`.
        discard_buffer: Whether to discard points lying in the buffer zone and instead use points outside the
            center zone as the merging buffer. Defaults to :code:`False`.
    """

    def __init__(
        self,
        *,
        invalid_instance_id: int = -1,
        merging_criterion: Literal["iou", "overlap_smaller"] = "overlap_smaller",
        merging_threshold: float = 0.1,
        compute_overlap_only_for_overlapping_area: bool = True,
        discard_buffer: bool = False,
    ):
        self._invalid_instance_id = invalid_instance_id
        self._merging_criterion: Literal["iou", "overlap_smaller"] = merging_criterion
        self._merging_threshold = merging_threshold
        self._discard_buffer = discard_buffer
        self._compute_overlap_only_for_overlapping_area = compute_overlap_only_for_overlapping_area

    def _merge_tiles(
        self,
        state_array_key: str,
        state_array: npt.NDArray,
        tile_dict: Dict[str, Union[str, torch.Tensor]],
        tile_dict_np: Dict[str, Any],
        *,
        extra_state_arrays: Optional[Dict[str, npt.NDArray]] = None,
        extra_state_dicts: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> npt.NDArray:
        """
        Merges the labels for a new tile with those of the already predicted tiles. This method implements the merging
        of predicted instances (:code:`instance_segmentation` key) and delegates the merging of other outputs to the
        :code:`DefaultTileMerger`. Instances are merged using overlap-based merging.

        Args:
            state_array_key: Unique identifier of the state array in which to insert the predictions.
            state_array: State array in which to insert the predictions (can be modified in place).
            tile_dict: Dictionary containing all model inputs and outputs for the new tile, which can be used to
                implement more advanced merging approaches. The keys of the dictionary depend on the model architecture.
            tile_dict_np: tile_dict with numpy arrays instead of PyTorch tensors.
            extra_state_arrays: Additional state arrays as defined in :code:`additional_state_arrays()`, which can be
                used to implement more complex merging strategies.
            extra_state_dicts: Additional state dictionaries as defined in :code:`additional_state_dicts`, which can be
                used to implement more complex merging strategies.

        Returns:
            Updated state array with merged state (the state array may also be modified in place).

        Shape:
            - :code:`state_array`: :math:`(N)`
            - :code:`extra_state_arrays`: Dictionary whose elements are arrays of shape :math:`(N)`.
            - Output:
                - :code:`state_array`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points in the point cloud

        Raises:
            ValueError: If no buffer mask is included in the tile dictionary.
        """

        if state_array_key != "instance_segmentation":
            return super()._merge_tiles(
                state_array_key,
                state_array,
                tile_dict,
                tile_dict_np,
                extra_state_arrays=extra_state_arrays,
                extra_state_dicts=extra_state_dicts,
            )

        if "is_in_overlap" not in tile_dict_np:
            raise ValueError("An overlap mask must be provided when using an overlap-based tile merger.")

        tile_labels = tile_dict_np[state_array_key]

        point_indices = tile_dict_np["indices"]

        overlap_mask = tile_dict_np["is_in_overlap"]

        if self._discard_buffer and "is_in_buffer" in tile_dict_np:
            non_buffer_mask = ~tile_dict_np["is_in_buffer"]
            tile_labels = tile_labels[non_buffer_mask]
            point_indices = point_indices[non_buffer_mask]
            overlap_mask = overlap_mask[non_buffer_mask]

        return overlap_based_tile_merging(
            state_array,
            tile_labels,
            point_indices,
            is_in_overlap=overlap_mask,
            compute_overlap_only_for_overlapping_area=self._compute_overlap_only_for_overlapping_area,
            invalid_instance_id=self._invalid_instance_id,
            merging_criterion=self._merging_criterion,
            merging_threshold=self._merging_threshold,
        )
