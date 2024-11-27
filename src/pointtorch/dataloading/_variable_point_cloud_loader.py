""" Dataloader for batches of point clouds with a varying number of points per point cloud. """

__all__ = ["VariablePointCloudLoader", "worker_init_fn"]

import random
from typing import Any, Callable, cast, Dict, Iterator, List, Optional, Union

import numpy
import torch
from torch.utils.data import DataLoader, Dataset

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

        # replace the random generator with a generator seeded with the worker seed so that each copy of the dataset
        # returns different samples
        if hasattr(worker_dataset, "generator"):
            worker_dataset.generator = numpy.random.default_rng(worker_seed)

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
        overwrite_cache: Whether cached files should be ignored and overwritten. Defaults to `False`.
        kwargs: Keyword arguments to be passed to PyTorch's DataLoader class.

    Raises:
        ValueError: If both :code:`batch_size` and :code:`max_points_per_batch` are :code:`None` or if
            :code:`batch_size` is not a positive integer.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        batch_size: Optional[int] = None,
        collate_fn: Callable = collate_variable_size_batch,
        max_points_per_batch: Optional[int] = None,
        num_samples: Optional[int] = None,
        num_workers: int = 0,
        overwrite_cache: bool = False,
        **kwargs: Any,
    ):

        if batch_size is None and max_points_per_batch is None:
            raise ValueError("Either the batch size or the maximum number of points per batch must be specified.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("The batch size must be a positive integer.")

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
        self._num_workers = num_workers
        self._collate_fn = collate_fn
        self._overwrite_cache = overwrite_cache

        self._loader: Optional[Iterator[DataLoader]] = None
        self._drawn_point_clouds = 0
        self._next_point_cloud = None

    def __iter__(self):
        self._loader = iter(self._data_loader)
        self._drawn_point_clouds = 0
        self._next_point_cloud = None
        return self

    def __next__(self) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """
        Creates a batch containing a variable number of points per point cloud.

        Returns:
            Collated batch whose structure depends on `self.collate_fn`.
        """

        if self._drawn_point_clouds == self._num_samples:
            raise StopIteration

        n_points = 0
        drawn_point_clouds = []
        try:
            while True:
                if self._next_point_cloud is None:
                    next_point_cloud = cast(Iterator[DataLoader], self._loader).__next__()[0]  # type: ignore[index]
                else:
                    next_point_cloud = self._next_point_cloud

                next_point_cloud_size = len(next_point_cloud["points"])

                if next_point_cloud_size == 0:
                    raise ValueError("Encountered an empty batch item")

                if self._batch_size is not None:
                    drawn_point_clouds.append(next_point_cloud)
                    self._drawn_point_clouds += 1
                    if len(drawn_point_clouds) == self._batch_size:
                        break
                else:
                    if (
                        n_points + next_point_cloud_size <= self._max_points_per_batch  # type: ignore[operator]
                        or n_points == 0
                    ):
                        drawn_point_clouds.append(next_point_cloud)
                        n_points += next_point_cloud_size
                        self._drawn_point_clouds += 1
                        self._next_point_cloud = None
                    else:
                        self._next_point_cloud = next_point_cloud
                        break
                if self._drawn_point_clouds == self._num_samples:
                    break

            return self._collate_fn(drawn_point_clouds)
        except StopIteration as exception:
            if len(drawn_point_clouds) > 0:  # return last incomplete batch
                return self._collate_fn(drawn_point_clouds)

            raise StopIteration from exception
