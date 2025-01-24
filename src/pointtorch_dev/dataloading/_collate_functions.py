""" Custom collate functions for PyTorch data loaders. """

__all__ = ["collate_variable_size_batch", "identity_collate"]

from typing import Any, Dict, List, Union, cast

import numpy
import torch


def collate_variable_size_batch(
    batch_items: List[Dict[str, Union[str, torch.Tensor, numpy.ndarray]]]
) -> Dict[str, Union[List[str], torch.Tensor]]:
    r"""
    Collate function for batches where the batch items contain a varying number of points.

    The input of the collate function is a list of batch items, where each batch item is represented by a dictionary.
    The values of the dictionaries must be either numpy arrays or PyTorch tensors. The list of dictionaries is merged
    into to a single dictionary by concatenating the numpy arrays or PyTorch tensors of all batch items without creating
    a new batch dimension. The resulting tensors have shape :math:`(N_1 + ... + N_B, ...)` where
    :math:`N_i = \text{ number of points in the i-th input point cloud}`. Since there is no additional batch dimension,
    the information which point belongs to which point cloud is encoded by adding two entries to the dictionary:
    `batch_indices` and `point_cloud_sizes`. `batch_indices` has shape :math:`(N_1 + ... + N_n)` where
    :math:`N_i = \text{ number of points in the i-th neighborhood}` and contains indices that indicate to which point
    cloud in the batch a point belongs. `point_cloud_sizes` has shape :math:`(B)`, where `B = batch size` and contains
    the size of each point cloud in the batch. More details on batching point clouds of variable size, are given in
    `Thomas, Hugues. Learning new representations for 3D point cloud semantic segmentation. Doctoral dissertation.
    Université Paris sciences et lettres, 2019. (sections IV.2.7.a and IV.2.7.c) \
    <https://pastel.hal.science/tel-02458455/file/2019PSLEM048_archivage.pdf>`__.

    Args:
        batch_items: List of dictionaries, where each dictionary represents one batch item. All dictionaries are
            expected to contain the same keys. All dictionaries must at least contain the key `"points", representing
            the points of the respective point cloud.  Keys representing additional points that should not be used as
            model input, but are still included in the batch (i.e., for interpolation during prediction), should have
            the prefix `not_selected`.

    Returns:
        A single dictionary representing the collated batch. The concatenated tensors contained in the dictionary
        have shape :math:`(N_1 + ... + N_n, ...)` where :math:`N_i = \text{ number of points in the i-th neighborhood}`.

    Raises:
        ValueError: If the list of batch items is empty.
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
        is_string_component = False
        for idx, batch_item in enumerate(batch_items):
            if isinstance(batch_item[key], str):
                is_string_component = True
                batch_component.append(cast(str, batch_item[key]))
            elif isinstance(batch_item[key], numpy.ndarray):
                batch_component.append(torch.from_numpy(batch_item[key]))
            else:
                batch_component.append(cast(torch.Tensor, batch_item[key]))

            if key in point_keys:
                batch_indices[key].extend([idx] * len(batch_item[key]))
                point_cloud_sizes[key].append(len(batch_item[key]))

        if is_string_component:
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
