"""Score-based tile merger class."""

__all__ = ["ScoreBasedTileMerger"]

from typing import Dict, List, Literal, Any, cast, Optional
import numpy.typing as npt
import torch

from pointtorch_dev.dataloading import score_based_tile_merging
from ._default_tile_merger import DefaultTileMerger


class ScoreBasedTileMerger(DefaultTileMerger):
    """
    Tile merger class that uses an score-based approach to merge instances.

    Args:
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Must be either zero
            or a negative number. Defaults to `-1`.
        min_instance_score: Minimum confidence score of the instances to keep after non-maximum suppression.
            Defaults to `0.4`
        matrix_nms_kernel: Kernel to be used for matrix-based non-maximum suppression: :code:`"linear"` |
            :code:`"gaussian"`. Defaults to :code:`"linear"`.
        resolve_overlaps: If :code:`True`, any points that remain assigned to multiple instances after non-maximum
            suppression are assigned to the instance with the highest quality score. If :code:`False`, overlapping
            points are assigned arbitrarily among the instances that contain them. Defaults to :code:`False`.
        discard_fragment_threshold: If not :code:`None`, newly added instances are discarded when more than this
            fraction of their points is lost during overlap resolution after merging. Defaults to :code:`0.5`.
    """

    def __init__(
        self,
        *,
        invalid_instance_id: int = -1,
        min_instance_score: float = 0.4,
        matrix_nms_kernel: Literal["linear", "gaussian"] = "linear",
        resolve_instance_overlaps: bool = False,
        discard_fragment_threshold: Optional[float] = 0.3,
    ):
        self._invalid_instance_id = invalid_instance_id
        self._min_instance_score = min_instance_score
        self._matrix_nms_kernel = matrix_nms_kernel
        self._resolve_instance_overlaps = resolve_instance_overlaps
        self._discard_fragment_threshold = discard_fragment_threshold

    def _merge_tiles(  # pylint: disable=too-many-positional-arguments
        self,
        state_array_key: str,
        state_array: npt.NDArray,
        tile_dict: Dict[str, Any],
        tile_dict_np: Dict[str, Any],
        *,
        extra_state_arrays: Optional[Dict[str, npt.NDArray]] = None,
        extra_state_dicts: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> npt.NDArray:
        """
        Merges the labels for a new tile with those of the already predicted tiles. This method implements the merging
        of predicted instances (:code:`instance_segmentation` key) and delegates the merging of other outputs to the
        :code:`DefaultTileMerger`. Instances are merged using score-based merging.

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
            ValueError: If the tile to merge does not include a buffer region.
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

        if "is_in_buffer" not in tile_dict_np:
            raise ValueError("Score-based merging requires tiles with a buffer region.")

        tile_labels = tile_dict_np[state_array_key]
        is_in_buffer = tile_dict_np["is_in_buffer"]
        point_indices = tile_dict_np["indices"]

        instance_scores_state_dict: Dict[int, float]
        instance_scores_state_dict = extra_state_dicts["instance_scores"]  # type: ignore[assignment, index]

        invalid_instance_id = self._invalid_instance_id
        merged_instance_ids, merged_instance_scores = score_based_tile_merging(
            state_array,
            tile_labels,
            point_indices,
            is_in_buffer,
            instance_scores_state_dict,
            cast(Dict[int, float], tile_dict_np["instance_scores"]),
            min_instance_score=self._min_instance_score,
            discard_fragment_threshold=self._discard_fragment_threshold,
            invalid_instance_id=invalid_instance_id,
            matrix_nms_kernel=self._matrix_nms_kernel,
            device=cast(torch.Tensor, tile_dict["instance_segmentation"]).device,
            resolve_overlaps=self._resolve_instance_overlaps,
        )

        instance_scores_state_dict.clear()
        instance_scores_state_dict.update(merged_instance_scores)

        return merged_instance_ids

    def additional_state_dicts(self) -> List[str]:
        """
        Returns:
            Names of additional necessary state dictionaries that should be provided by the caller to
            :code:`merge_tiles`.
        """

        return ["instance_scores"]
