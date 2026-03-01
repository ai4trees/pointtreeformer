"""Dataloader for batches of point clouds with a varying number of points per point cloud."""

__all__ = ["VariablePointCloudLoader", "worker_init_fn"]

import random
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

import numpy
import torch
from torch.utils.data import DataLoader, Dataset

from pointtorch import PointCloud
from ._collate_functions import collate_variable_size_batch, identity_collate


def worker_init_fn(worker_id: int) -> None:  # pragma: no cover
    """
    Initialization function for data loading worker processes that ensures that each worker process uses a different
    seed and thus returns different samples. More details are provided in the
    `PyTorch documentation <https://pytorch.org/docs/stable/notes/randomness.html#dataloader>`__.
    """
    del worker_id
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        worker_seed = worker_info.seed % 2**32
        worker_dataset = worker_info.dataset

        # replace the random seed with the worker seed so that each copy of the dataset produces different augmentations
        if hasattr(worker_dataset, "set_seed"):
            worker_dataset.set_seed(worker_seed)

        numpy.random.seed(worker_seed)
        random.seed(worker_seed)


class VariablePointCloudLoader:
    """
    Dataloader for batches of point clouds with a varying number of points per point cloud. This dataloader supports
    two batching modes:

    - | Fixed number of point clouds per batch: In this case, each batch contains the same number of point clouds. Since
      | the number of points per point cloud is variable, the total number of points per batch may vary strongly between
      | batches. To use this batching mode, `batch_size` must be specified and `max_points_per_batch` must be set to
      | `None`.
    - | Maximum total number of points per batch: In this case, the number of point clouds per batch is variable. As
      | many point clouds are packed into one batch as the total number of points in the batch remains below the
      | specified maximum number of points per batch. Each batch contains at least one point cloud. If a single point
      | cloud contains more points than the specified maximum number of points per batch, the specified maximum number
      | of points per batch is exceeded. To use this batching mode, `max_points_per_batch` must be specified and
      | `batch_size` must be set to `None`.

    Args:
        dataset: Dataset from which point clouds are to be loaded.
        batch_size: Batch size, i.e., the number of point clouds per batch. Either :code:`batch_size` or
            :code:`max_points_per_batch` must not be `None`. Defaults to `None`.
        collate_fn: Collate function to be used to pack the batch items. By default,
            py:meth:`pointtorch.dataloading.collate_variable_size_batch` is used.
        max_points_per_batch: Maximum number of points per batch. Either :code:`batch_size` or
            :code:`max_points_per_batch` must not be :code:`None`. Defaults to :code:`None`.
        num_samples: Maximum number of point clouds to load from the dataset. If set to `None`, the data loader will
            iterate over the whole dataset. Defaults to `None`.
        kwargs: Keyword arguments to be passed to PyTorch's DataLoader class.

    Raises:
        ValueError: If both :code:`batch_size` and :code:`max_points_per_batch` are both :code:`None` or both !=
            :code:`None`.
        ValueError: If :code:`batch_size`, :code:`max_points_per_batch`, or :code:`num_samples` are not a positive
            integers.
        ValueError: If :code:`point_count_keys` is an empty list.
    """

    def __init__(
        self,
        dataset: Dataset,
        point_count_keys: List[str],
        *,
        batch_size: Optional[int] = None,
        collate_fn: Callable = collate_variable_size_batch,
        max_points_per_batch: Optional[int] = None,
        num_samples: Optional[int] = None,
        num_workers: int = 0,
        **kwargs: Any,
    ):

        if batch_size is None and max_points_per_batch is None:
            raise ValueError("Either the batch size or the maximum number of points per batch must be specified.")
        if batch_size is not None and max_points_per_batch is not None:
            raise ValueError("Batch size and maximum number of points per batch cannot be specified both.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("The batch size must be a positive integer.")
        if max_points_per_batch is not None and max_points_per_batch <= 0:
            raise ValueError("The maximum number of points per batch must be a positive integer.")
        if num_samples is not None and num_samples <= 0:
            raise ValueError("The number of samples must be a positive integer.")
        if len(point_count_keys) == 0:
            raise ValueError("Point count keys are empty")

        self.dataset = dataset

        # this dataloader is used internally to load single point clouds from the input dataset
        self._data_loader = DataLoader(
            dataset,
            batch_size=1,
            collate_fn=identity_collate,
            num_workers=num_workers,
            worker_init_fn=worker_init_fn,
            **kwargs,
        )

        self._batch_size = batch_size
        self._max_points_per_batch = max_points_per_batch
        self._num_samples = num_samples
        self._collate_fn = collate_fn
        self._point_count_keys = point_count_keys

    def __iter__(  # pylint: disable=too-many-branches
        self,
    ) -> Iterator[Dict[str, Union[torch.Tensor, List[torch.Tensor]]]]:
        """
        Returns an iterator over the dataset, which creates batches containing a variable number of points per point
        cloud.

        Returns:
            Collated batch whose structure depends on `self.collate_fn`.
        """
        loader = iter(self._data_loader)
        num_drawn_point_clouds = 0
        next_point_cloud: Optional[PointCloud] = None
        exhausted = False

        while (self._num_samples is None or num_drawn_point_clouds < self._num_samples) and not exhausted:

            drawn_point_clouds = []
            num_points: dict[str, int] = {}
            is_first_point_cloud = True
            while True:
                try:
                    if next_point_cloud is None:
                        curr_point_cloud = next(loader)[0]
                    else:
                        curr_point_cloud = next_point_cloud
                        next_point_cloud = None
                except StopIteration:
                    exhausted = True
                    break

                if len(num_points) == 0:
                    num_points = {key: 0 for key in self._point_count_keys}
                all_point_clouds_empty = True
                for key in self._point_count_keys:
                    curr_point_cloud_size = len(curr_point_cloud[key])
                    if curr_point_cloud_size > 0:
                        all_point_clouds_empty = False

                if all_point_clouds_empty:
                    continue

                if self._batch_size is not None:
                    drawn_point_clouds.append(curr_point_cloud)
                    num_drawn_point_clouds += 1

                    if len(drawn_point_clouds) == self._batch_size:
                        break
                else:
                    point_cloud_fits = True
                    for key in self._point_count_keys:
                        if (
                            num_points[key] + len(curr_point_cloud[key])  # type: ignore[operator]
                            > self._max_points_per_batch
                            # or num_points == 0
                        ):
                            point_cloud_fits = False
                    if point_cloud_fits or is_first_point_cloud:
                        drawn_point_clouds.append(curr_point_cloud)

                        for key in self._point_count_keys:
                            num_points[key] += len(curr_point_cloud[key])

                        num_drawn_point_clouds += 1
                        next_point_cloud = None
                        is_first_point_cloud = False
                    else:
                        next_point_cloud = curr_point_cloud
                        break
                if num_drawn_point_clouds == self._num_samples:
                    break

            if len(drawn_point_clouds) > 0:
                yield self._collate_fn(drawn_point_clouds)
