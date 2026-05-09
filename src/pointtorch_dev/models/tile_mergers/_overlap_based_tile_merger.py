"""Overlap-based tile merger class."""

__all__ = ["OverlapBasedTileMerger"]

from typing import Dict, Literal, Union, Optional, Any, List
import numpy.typing as npt
import torch

from pointtorch_dev.dataloading import overlap_based_tile_merging
from ._default_tile_merger import DefaultTileMerger


class OverlapBasedTileMerger(DefaultTileMerger):
    """
    Tile merger class that uses an overlap-based approach to merge instances.

    The merger can optionally use per-point instance probabilities for two purposes:
    1. To resolve write conflicts when a point already has an assigned instance ID.
    2. To compute a soft overlap score instead of a binary overlap value when matching new instances to
       already existing instances.

    Args:
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Must be either zero or
            a negative number. Defaults to `-1`.
        merging_criterion: Criterion that should be used to decide whether to merge two instances: :code:`"iou"`: the
            intersection over union of two instances is considered. :code:`"overlap_smaller"`: the overlap with the
            smaller of the two instances is considered. :code:`iou_overlap_smaller`: The maximum of both criteria is
            considered. Defaults to :code:`"overlap_smaller"`.
        merging_threshold: Threshold value for the minimum overlap of instances at which the instances are merged.
            Defaults to `0.1`.
        allow_multiple_matches: Whether the matching should allow a new instance to merge with multiple existing
            instances if the respective values for the merging criterion are above the merging threshold. When multiple
            merge operations from the same tile touch the same original existing instances, they are consolidated during
            the deferred write stage so they end up in one shared final instance.
        attenuate_buffer: Factor by which to decay point probabilities within the buffer area. Only relevant if
            :code:`use_soft_overlap` is :code:`True` or :code:`instance_write_resolution` is :code:`"probability"`.
        compute_overlap_only_for_overlapping_area: Whether the overlap between instances should be computed only for the
            area in which the point cloud tile overlaps with the existing predictions (instead of for the entire point
            cloud). Defaults to :code:`True`.
        discard_buffer_threshold: If not :code:`None` and not a negative number, tile instances with more than this
            fraction of their points in the buffer are discarded before merging. If set to :code:`None`, all instances
            in the buffer are kept. Defaults to :code:`None`.
        min_points_per_instance: Minimum number of points required for an instance to remain after all merge operations
            of a tile have been applied. Instances with fewer points are discarded. Defaults to :code:`None`.
        instance_write_resolution: Strategy for writing instance IDs to points that already have an assigned instance
            ID. :code:`"preserve_existing"`: writes only to previously unassigned points | :code:`"probability"`:
            updates a point if the new instance probability is higher than the stored one. Defaults to
            :code:`"preserve_existing"`.
        overlap_smaller_containment_attenuation: Whether containment-based attenuation should be applied for
            :code:`"overlap_smaller"`-based matches. Defaults to :code:`True`.
        use_soft_overlap: Whether to compute overlap values from mask probabilities instead of binary masks. Defaults to
            :code:`False`.
        instance_probability_key: Name of the state array containing per-point instance probabilities.
            Defaults to :code:`"instance_probabilities"`. Only relevant if :code:`instance_write_resolution` is
            :code:`probability` or :code:`use_soft_overlap` is :code:`True`.
    """

    def __init__(
        self,
        *,
        invalid_instance_id: int = -1,
        merging_criterion: Literal["iou", "overlap_smaller", "iou_overlap_smaller"] = "iou_overlap_smaller",
        merging_threshold: float = 0.1,
        allow_multiple_matches: bool = True,
        attenuate_buffer: Optional[float] = None,
        compute_overlap_only_for_overlapping_area: bool = True,
        discard_buffer_threshold: Optional[float] = None,
        min_points_per_instance: Optional[int] = None,
        instance_write_resolution: Literal["preserve_existing", "probability"] = "preserve_existing",
        overlap_smaller_containment_attenuation: bool = True,
        use_soft_overlap: bool = False,
        instance_probability_key: str = "instance_probabilities",
    ):
        self._invalid_instance_id = invalid_instance_id
        self._merging_criterion: Literal["iou", "overlap_smaller", "iou_overlap_smaller"] = merging_criterion
        self._merging_threshold = merging_threshold
        self._allow_multiple_matches = allow_multiple_matches
        self._attenuate_buffer = attenuate_buffer
        self._discard_buffer_threshold = discard_buffer_threshold
        self._min_points_per_instance = min_points_per_instance
        self._compute_overlap_only_for_overlapping_area = compute_overlap_only_for_overlapping_area
        self._instance_write_resolution = instance_write_resolution
        self._overlap_smaller_containment_attenuation = overlap_smaller_containment_attenuation
        self._use_soft_overlap = use_soft_overlap
        self._instance_probability_key = instance_probability_key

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
            ValueError: If no overlap mask is included in the tile dictionary.
        """

        if state_array_key == self._instance_probability_key:
            # the instance probability state array is merged together with the instance ID array and does not need a
            # separate merging pass
            return state_array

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

        tile_instance_probabilities = None
        full_instance_probabilities = None
        if self._instance_write_resolution == "probability" or self._use_soft_overlap:
            tile_instance_probabilities = tile_dict_np[self._instance_probability_key]
            full_instance_probabilities = extra_state_arrays[self._instance_probability_key]  # type: ignore[index]

        overlap_mask = tile_dict_np["is_in_overlap"]

        return overlap_based_tile_merging(
            state_array,
            tile_dict_np[state_array_key],
            tile_dict_np["indices"],
            is_in_overlap=overlap_mask,
            is_in_buffer=tile_dict_np.get("is_in_buffer"),
            full_instance_probabilities=full_instance_probabilities,
            tile_instance_probabilities=tile_instance_probabilities,
            compute_overlap_only_for_overlapping_area=self._compute_overlap_only_for_overlapping_area,
            discard_buffer_threshold=self._discard_buffer_threshold,
            attenuate_buffer=self._attenuate_buffer,
            min_points_per_instance=self._min_points_per_instance,
            instance_write_resolution=self._instance_write_resolution,
            invalid_instance_id=self._invalid_instance_id,
            merging_criterion=self._merging_criterion,
            merging_threshold=self._merging_threshold,
            allow_multiple_matches=self._allow_multiple_matches,
            overlap_smaller_containment_attenuation=self._overlap_smaller_containment_attenuation,
            use_soft_overlap=self._use_soft_overlap,
        )

    def additional_state_arrays(self) -> List[str]:
        """
        Returns:
            Names of additionally necessary state arrays that should be provided by the caller to
            :code:`merge_tiles`.

            The instance probability state array is required if probability-based write resolution or soft overlap is
            enabled.
        """

        if self._instance_write_resolution == "probability" or self._use_soft_overlap:
            return [self._instance_probability_key]
        return []
