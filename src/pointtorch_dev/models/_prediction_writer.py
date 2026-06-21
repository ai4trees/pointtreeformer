"""Callback that stores the predictions of a model in a file."""

__all__ = ["PredictionWriter"]

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Union

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import Callback
import numpy as np
import torch
from pointtorch import PointCloud

from ._base_model import BaseModel


class PredictionWriter(Callback):
    """Callback that stores the predictions of a model in a file."""

    def __init__(
        self,
        output_dir: Union[str, Path],
        output_format: str = "laz",
    ):
        self._output_dir = Path(output_dir) if isinstance(output_dir, str) else output_dir
        self._output_format = output_format
        self._thread_pool_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prediction-writer")
        self._pending_futures: List[Future[None]] = []

    def _flush_pending_writes(self) -> None:
        """
        Waits for all queued background writes to finish and raises any worker exception.
        """
        pending_futures = self._pending_futures
        self._pending_futures = []
        for future in pending_futures:
            future.result()

    def _write_prediction(self, point_cloud: PointCloud, output_file_path: Path) -> None:
        """
        Writes predictions for one point cloud to disk.

        Args:
            point_cloud: Full-resolution point cloud.
            output_file_path: Output file path to write.
        """

        output_file_path.parent.mkdir(parents=True, exist_ok=True)
        point_cloud.to(output_file_path)

    def write_prediction(self, pl_module: BaseModel, dataset_partition: str, dataset_id: str) -> None:
        """
        Queues writing predictions for a point cloud to a file in a background thread.

        Args:
            pl_module: Model for which to save the predictions.
            dataset_partition: Data subset for which to save the predictions: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            dataset_id: ID of the dataset for which to save the predictions.

        Raises:
            ValueError: If the prediction for the specified dataset is incomplete.
        """
        if not pl_module.prediction_finished[dataset_partition][dataset_id]:
            raise ValueError("PredictionWriter was called before all points were predicted.")

        point_cloud = pl_module.load_point_cloud(dataset_partition, dataset_id).copy()

        point_cloud.drop(["is_in_downsampled"], axis=1, inplace=True, errors="ignore")

        for column_name, state_key in pl_module.output_columns().items():
            prediction = getattr(pl_module, f"state_array_{state_key}")[dataset_partition][dataset_id]
            if self._output_format in ["las", "laz"]:
                if len(column_name) > 32:
                    column_name = column_name.replace("prediction", "pred")
                    column_name = column_name[:32]
            point_cloud[column_name] = prediction

        output_file_path = self._output_dir / f"{dataset_id}.{self._output_format}"
        future = self._thread_pool_executor.submit(self._write_prediction, point_cloud, output_file_path)
        self._pending_futures.append(future)

    def on_predict_batch_end(  # pylint: disable=too-many-positional-arguments
        self,
        trainer: Trainer,
        pl_module: BaseModel,  # type: ignore[override]
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        dataset_partition = pl_module.dataset_partition(dataloader_idx)
        for dataset_id in np.unique(batch["dataset_id"], sorted=False):
            if pl_module.prediction_finished[dataset_partition][dataset_id]:
                self.write_prediction(pl_module, dataset_partition, dataset_id)

    def on_validation_batch_end(  # pylint: disable=too-many-positional-arguments
        self,
        trainer: Trainer,
        pl_module: BaseModel,  # type: ignore[override]
        outputs: Dict[str, torch.Tensor],  # type: ignore[override]
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        self.on_predict_batch_end(trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=dataloader_idx)

    def on_test_batch_end(  # pylint: disable=too-many-positional-arguments
        self,
        trainer: Trainer,
        pl_module: BaseModel,  # type: ignore[override]
        outputs: Dict[str, torch.Tensor],  # type: ignore[override]
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        self.on_predict_batch_end(trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=dataloader_idx)

    def on_predict_end(self, trainer: Trainer, pl_module: BaseModel) -> None:  # type: ignore[override]
        del trainer
        del pl_module

        self._flush_pending_writes()

    def on_test_end(self, trainer: Trainer, pl_module: BaseModel) -> None:  # type: ignore[override]
        del trainer
        del pl_module

        self._flush_pending_writes()

    def on_validation_end(self, trainer: Trainer, pl_module: BaseModel) -> None:  # type: ignore[override]
        del trainer
        del pl_module

        self._flush_pending_writes()

    def teardown(self, trainer: Trainer, pl_module: BaseModel, stage: str) -> None:  # type: ignore[override]
        del trainer
        del pl_module

        try:
            self._flush_pending_writes()
        finally:
            self._thread_pool_executor.shutdown(wait=True)
