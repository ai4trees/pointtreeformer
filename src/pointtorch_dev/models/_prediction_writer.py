"""Callback that stores the predictions of a model in a file."""

__all__ = ["PredictionWriter"]

from pathlib import Path
import re
from typing import Dict, List, Sequence, Union, Optional

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import Callback
import numpy as np
import torch

from pointtorch import read

from ._base_model import BaseModel


class PredictionWriter(Callback):
    """Callback that stores the predictions of a model in a file."""

    def __init__(
        self,
        input_files: Sequence[Union[str, Path]],
        output_dir: Union[str, Path],
        output_format: Optional[str] = None,
    ):
        self._current_dataset_ids: List[str] = []
        self._input_files = [Path(file) if isinstance(file, str) else file for file in input_files]
        self._output_dir = Path(output_dir) if isinstance(output_dir, str) else output_dir
        self._output_format = output_format

    def write_prediction(self, pl_module: BaseModel, dataset_partition: str, dataset_id: str) -> None:
        """
        Writes predictions for a point cloud to a file.

        Args:
            pl_module: Model for which to save the predictions.
            dataset_partition: Data subset for which to save the predictions: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            dataset_id: ID of the dataset for which to save the predictions.

        Raises:
            ValueError: If the prediction for the specified dataset is incomplete.
        """

        current_file_path = None
        for file_path in self._input_files:
            matches = re.findall(r".*" + dataset_id + r"\.[a-zA-Z]+", str(file_path))
            if len(matches) > 0:
                current_file_path = file_path
                break
        assert current_file_path is not None
        point_cloud = read(current_file_path)
        point_cloud.drop("is_in_downsampled", axis=1, inplace=True)

        if not pl_module.prediction_finished[dataset_partition][dataset_id]:
            raise ValueError("PredictionWriter was called before all points were predicted.")

        for column_name, state_key in pl_module.output_columns().items():
            prediction = getattr(pl_module, f"state_array_{state_key}")[dataset_partition][dataset_id]
            point_cloud[column_name] = prediction

        file_extension = (
            f".{self._output_format}" if self._output_format is not None else Path(current_file_path).suffix
        )
        file_path = self._output_dir / f"{dataset_id}{file_extension}"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        point_cloud.to(file_path)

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
