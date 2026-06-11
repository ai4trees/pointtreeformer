"""Default tile merger."""

__all__ = ["DefaultTileMerger"]

from typing import Dict, Any, cast, List, Optional, final
import numpy as np
import numpy.typing as npt

import torch


class DefaultTileMerger:
    """
    Default tile merger that discards the buffer from a new tile and inserts the predictions of the non-buffer points of
    the new tile into the state array without further modification.
    """

    @staticmethod
    def _torch_to_numpy(tile_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Static function that transforms PyTorch tensors in a tile dictionary to numpy arrays.

        Args:
            tile_dict: Tile dictionary to transform.

        Returns:
            Transformed tile dictionary.
        """
        tile_dict_np = {}

        for key in tile_dict.keys():
            if isinstance(tile_dict[key], torch.Tensor):
                tile_dict_np[key] = cast(torch.Tensor, tile_dict[key]).detach().cpu().numpy()
            else:
                tile_dict_np[key] = tile_dict[key]

        return tile_dict_np

    @final
    def merge_tiles(
        self,
        state_array_key: str,
        state_array: npt.NDArray,
        tile_dict: Dict[str, Any],
        *,
        extra_state_arrays: Optional[Dict[str, npt.NDArray]] = None,
        extra_state_dicts: Optional[Dict[str, Any]] = None,
    ) -> npt.NDArray:
        """
        Merges the labels for a new point cloud tile with those of the already predicted tiles.
        Calls the internal function :code:`_merge_tiles` which can be overridden by subclasses.

        Args:
            state_array_key: Unique identifier of the state array in which to insert the predictions.
            state_array: State array in which to insert the predictions (can be modified in place).
            tile_dict: Dictionary containing all model inputs and outputs for the new tile, which can be used to
                implement more advanced merging approaches. The keys of the dictionary depend on the model architecture.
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
        """

        self._validate_input(extra_state_arrays, extra_state_dicts)
        tile_dict_np = self._torch_to_numpy(tile_dict)

        return self._merge_tiles(
            state_array_key,
            state_array,
            tile_dict,
            tile_dict_np,
            extra_state_arrays=extra_state_arrays,
            extra_state_dicts=extra_state_dicts,
        )

    def __call__(self, *args, **kwargs):
        return self.merge_tiles(*args, **kwargs)

    def _merge_tiles(  # pylint: disable=too-many-positional-arguments, unused-argument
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
        Merges the labels for a new point cloud tile with those of the already predicted tiles. This method only
        discards the buffer from the new tile and inserts the predictions of the non-buffer points of the tile into the
        state array without further modification.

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
        """
        tile_labels = tile_dict_np[state_array_key]

        is_in_center = tile_dict_np["is_in_center"]
        point_indices = tile_dict_np["indices"]

        if state_array_key.startswith("semantic_segmentation"):
            # Semantic predictions from the tile center always overwrite existing labels.
            # Outside the center, write only points that have not received any prediction yet.
            update_mask = np.logical_or(is_in_center, state_array[point_indices] == -1)
            update_indices = point_indices[update_mask]
            state_array[update_indices] = tile_labels[update_mask]
            return state_array

        tile_labels_without_buffer = tile_labels[is_in_center]
        point_indices_without_buffer = point_indices[is_in_center]
        state_array[point_indices_without_buffer] = tile_labels_without_buffer

        return state_array

    def _validate_input(
        self,
        extra_state_arrays: Optional[Dict[str, npt.NDArray]],
        extra_state_dicts: Optional[Dict[str, Dict[str, Any]]],
    ) -> None:
        """
        Checks that :code:`extra_state_arrays` and :code:`extra_state_dicts` contain all keys defined in
        :code:`additional_state_arrays()` and :code:`additional_state_dicts()`, respectively.

        Raises:
            ValueError: If :code:`extra_state_arrays` is :code:`None` but :code:`additional_state_arrays()` returns a
                non-empty list of required kesy or :code:`extra_state_dicts` is :code:`None` but
                :code:`additional_state_dicts()` returns a non-empty list of required keys.
            KeyError: If a key is missing in :code:`extra_state_arrays` or :code:`extra_state_dicts`.
        """

        required_dicts = self.additional_state_dicts()
        required_arrays = self.additional_state_arrays()

        if required_dicts:
            if extra_state_dicts is None:
                raise ValueError(f"{self.__class__.__name__} requires extra_state_dicts: {required_dicts}.")
            missing = [key for key in required_dicts if key not in extra_state_dicts]
            if len(missing) > 0:
                raise KeyError(f"Missing required extra_state_arrays keys: {missing}.")

        if required_arrays:
            if extra_state_arrays is None:
                raise ValueError(f"{self.__class__.__name__} requires extra_state_arrays: {required_arrays}.")

            missing = [key for key in required_arrays if key not in extra_state_arrays]
            if len(missing) > 0:
                raise KeyError(f"Missing required extra_state_dict keys: {missing}.")

    def additional_state_arrays(self) -> List[str]:
        """
        Returns:
            Names of additionally necessary state arrays that should be provided by the caller to
            :code:`merge_tiles`.
        """

        return []

    def additional_state_dicts(self) -> List[str]:
        """
        Returns:
            Names of additionally necessary state dictionaries that should be provided by the caller to
            :code:`merge_tiles`.
        """

        return []
