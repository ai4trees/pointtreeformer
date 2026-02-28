"""Custom collate functions for PyTorch data loaders."""

__all__ = ["collate_variable_size_batch", "identity_collate"]

from typing import Any, Dict, List, Union, cast

import numpy
import torch


def collate_variable_size_batch(
    batch_items: List[Dict[str, Union[str, torch.Tensor, numpy.ndarray]]],
) -> Dict[str, Union[List[Any], torch.Tensor]]:
    r"""
    Collate function for batches where the batch items contain a varying number of points.

    Each element in :code:`batch_items` must be a dictionary with identical keys. Array-like entries (NumPy arrays or
    PyTorch tensors) are concatenated across the batch without introducing a new batch dimension and converted into
    PyTorch tensors. Non-array entries (e.g., strings, dictionaries) are collected into Python lists of length `B`.

    All dictionary keys starting with :code:`"points"` are treated as variable-size point sets. For every such key
    (e.g., :code:`"points"`, :code:`"points_0"`), the corresponding arrays or tensors are concatenated along the first
    dimension, resulting in a tensor of shape :math:`(N_1 + \dots + N_B, ...)`, where :math:`N_i` denotes the number
    of points for that key in the i-th batch item.

    Since there is no additional batch dimension, the information which point belongs to which point cloud is encoded by
    adding two entries to the dictionary::

    - :code:`"batch_indices{suffix}"`: A tensor of shape :math:`(N_1 + \dots + N_B,)` containing the batch index for
      each element.
    - `"point_cloud_sizes{suffix}"`: A tensor of shape :math:`(B,)` containing the number of points for each batch item.

    Here, :code:`{suffix}` corresponds to the substring following :code:`"points"` in the original key.

    More details on batching point clouds of variable size, are given in `Thomas, Hugues. Learning new representations \
    for 3D point cloud semantic segmentation. Doctoral dissertation. Université Paris sciences et lettres, 2019. \
    (sections IV.2.7.a and IV.2.7.c) <https://pastel.hal.science/tel-02458455/file/2019PSLEM048_archivage.pdf>`__.

    Args:
        batch_items: List of dictionaries, where each dictionary represents one batch item. All dictionaries are
            expected to contain the same keys. Values must be either NumPy arrays, PyTorch tensors, or non-array
            objects (e.g., strings). All dictionaries must contain at least one key starting with :code:`"points",
            representing the points of the respective variable-sized point set.

    Returns:
        A single dictionary containing:
            - Concatenated tensors for all array-like inputs.
            - Lists for non-tensor inputs.
            - For each key :code:`"points{suffix}"`, additional tensors :code:`"batch_indices{suffix}"` and 
              :code:`"point_cloud_sizes{suffix}"`.

    Raises:
        ValueError: If :code:`batch_items` is empty.
    """

    if len(batch_items) == 0:
        raise ValueError("Batch is empty.")

    point_keys = [key for key in batch_items[0].keys() if key.startswith("points")]

    batch_components = batch_items[0].keys()
    batch_indices: Dict[str, List[int]] = {key: [] for key in point_keys}
    point_cloud_sizes: Dict[str, List[int]] = {key: [] for key in point_keys}

    collated_batch: Dict[str, Union[torch.Tensor, List[str]]] = {}

    for key in batch_components:
        batch_component: List[Union[str, torch.Tensor]] = []
        is_list_component = False
        for idx, batch_item in enumerate(batch_items):
            if isinstance(batch_item[key], numpy.ndarray):
                batch_component.append(torch.from_numpy(batch_item[key]))
            elif isinstance(batch_item[key], torch.Tensor):
                batch_component.append(cast(torch.Tensor, batch_item[key]))
            else:
                is_list_component = True
                batch_component.append(cast(str, batch_item[key]))

            if key in point_keys:
                batch_indices[key].extend([idx] * len(batch_item[key]))
                point_cloud_sizes[key].append(len(batch_item[key]))

        if is_list_component:
            collated_batch[key] = cast(List[str], batch_component)
        else:
            collated_batch[key] = torch.cat(cast(List[torch.Tensor], batch_component))

    for point_key in point_keys:
        suffix = point_key.removeprefix("points")
        collated_batch[f"batch_indices{suffix}"] = torch.tensor(batch_indices[point_key], dtype=torch.long)
        collated_batch[f"point_cloud_sizes{suffix}"] = torch.tensor(point_cloud_sizes[point_key], dtype=torch.long)

    return collated_batch


def identity_collate(batch: Any) -> Any:
    """
    Collate function that does not change the batch structure.

    Args:
        batch: A data batch.

    Returns:
        The unmodified batch.
    """

    return batch
