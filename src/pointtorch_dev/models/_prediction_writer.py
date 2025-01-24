""" Callback that stores the predictions of a deep learning model in a file. """

__all__ = ["PredictionWriter"]

from pathlib import Path
import re
from typing import Dict, List, Union, Optional

from lightning.pytorch import Trainer, LightningModule
from lightning.pytorch.callbacks import Callback
import numpy
import torch

from pointtorch import read


class PredictionWriter(Callback):
    """Callback that stores the predictions of a deep learning model in a file."""

    def __init__(
        self, input_files: List[Union[str, Path]], output_dir: Union[str, Path], output_format: Optional[str] = None
    ):
        self._current_dataset_ids: List[str] = []
        self._input_files = [Path(file) if isinstance(file, str) else file for file in input_files]
        self._output_dir = Path(output_dir) if isinstance(output_dir, str) else output_dir
        self._output_format = output_format

    def write_prediction(self, pl_module: LightningModule, datset_id: str) -> None:
        """
        Writes predictions for a point cloud to a file.

        Args:
            pl_module: Model for which to save the predictions.
            datset_id: ID of the dataset for which to save the predictions.
        """

        current_file_path = None
        for file_path in self._input_files:
            matches = re.findall(r".*" + datset_id + r"\.[a-zA-Z]+", str(file_path))
            if len(matches) > 0:
                current_file_path = file_path
                break
        assert current_file_path is not None
        point_cloud = read(current_file_path)

        if not pl_module.has_prediction["test"][datset_id].all():
            raise ValueError("PredictionWriter was called before all points were predicted.")

        for column_name, key in [
            ("classification", "semantic_segmentation"),
            ("coarse_classification", "coarse_semantic_segmentation"),
            ("instance_id", "instance_segmentation"),
        ]:
            prediction_dict = getattr(pl_module, key)["test"]
            prediction = prediction_dict.pop(datset_id, None)
            if isinstance(prediction, numpy.ndarray):
                point_cloud[column_name] = prediction
            del prediction

        file_extension = (
            f".{self._output_format}" if self._output_format is not None else Path(current_file_path).suffix
        )
        point_cloud.to(self._output_dir / f"{datset_id}{file_extension}")

    def on_predict_batch_start(  # pylint: disable=too-many-positional-arguments
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        next_dataset_ids = numpy.unique(batch["dataset_id"])
        new_dataset_ids = numpy.setdiff1d(next_dataset_ids, self._current_dataset_ids)
        for current_dataset_id in self._current_dataset_ids:
            if current_dataset_id not in next_dataset_ids:
                self.write_prediction(pl_module, current_dataset_id)
                self._current_dataset_ids.remove(current_dataset_id)

        self._current_dataset_ids.extend(new_dataset_ids)

    def on_predict_end(self, trainer: Trainer, pl_module):
        for current_dataset_id in self._current_dataset_ids:
            self.write_prediction(pl_module, current_dataset_id)
