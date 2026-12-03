"""Base class for implementing segmentation models."""  # pylint: disable=too-many-lines

__all__ = ["BaseModel", "MetricConfig", "StateArrayConfig", "StateDictConfig"]

from dataclasses import asdict
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, NotRequired, Optional, Sequence, Tuple, Type, TypedDict, Union, cast

from lightning.pytorch import LightningModule
from lightning.pytorch.profilers import Profiler, PassThroughProfiler
import numpy as np
import numpy.typing as npt
from pointtorch import PointCloud, read
from pointtorch.operations.numpy import voxel_downsampling
from pointtorch.operations.torch import knn_search
from scipy.spatial import KDTree
from timm.scheduler import CosineLRScheduler, PolyLRScheduler
from timm.scheduler.scheduler import Scheduler as TimmScheduler
import torch
from torchmetrics import Metric, MetricCollection

from pointtorch_dev.dataloading import PanopticSegmentationLoader
from pointtorch_dev.config.backbone_models import BackboneModelConfig
from .backbones import PointTransformerV3, UNet
from .tile_mergers import DefaultTileMerger

MetricConfig = TypedDict(
    "MetricConfig",
    {"key": str, "metric": Union[Metric, MetricCollection], "input_keys": List[str], "reduce_per_dataset": bool},
)
StateArrayConfig = TypedDict(
    "StateArrayConfig",
    {
        "key": str,
        "default": NotRequired[Union[float, int]],
        "dtype": NotRequired[Type],
        "is_target": NotRequired[bool],
    },
)
StateDictConfig = TypedDict(
    "StateDictConfig",
    {
        "key": str,
    },
)


# pylint: disable=unused-argument


class BaseModel(LightningModule):  # pylint: disable=too-many-public-methods, too-many-instance-attributes
    """
    Base class for segmentation models. The class implements the generic parts of the training and evaluation loops.
    Subclasses must at least overwrite the :code:`forward` and :code:`compute_loss` methods to implement model-specific
    behaviour.

    The class attribute :code:`supported_tasks` must be overwritten to specify the tasks supported by the model
    architecture (:code:`"panoptic_segmentation"`, :code:`"semantic_segmentation"`, or :code:`"instance_segmentation"`).

    Args:
        backbone_model: Configuration of the backbone model.
        epochs: Number of training epochs.
        task: Task for which to train the model: :code:`"panoptic_segmentation"` | :code:`"semantic_segmentation"` |
            :code:`"instance_segmentation"`.
        compute_train_metrics: Whether evaluation metrics should be computed for the training set. Defaults to
            :code:`True`.
        input_files: List of input files included in the datasets to be processed by the model. Must be provided when
            :code:`metrics_voxel_size` is not :code:`None` so that the model can access and load the full point clouds
            based on their file ID.
        learning_rate: Learning rate. Defaults to :math:`10^{-4}`.
        learning_rate_scheduler: Type of learning rate scheduler to use: :code:`"cosine_annealing"` |
            :code:`"polynomial"` | :code:`None`. Defaults to :code:`None`, which means that no learning rate
            scheduler is used.
        learning_rate_scheduler_min_lr: Minimum learning rate in case a learning rate scheduler is used. Defaults to 0.
        learning_rate_scheduler_power: Power used by the polynomial learning rate scheduler. Defaults to 0.9.
        learning_rate_scheduler_warmup: Number of warmup epochs in case a learning rate scheduler is used. Defaults to
            0.
        log_metrics_per_file: Whether the evaluation metrics for individual point cloud files should be logged. If set
            to :code:`False`, only the evaluation metrics aggregated over the entire training, validation, or test set
            are logged. Defaults to :code:`False`.
        metrics_device: Device on which to compute the metrics. Defaults to :code:`"cpu"`.
        metrics_voxel_size: Voxel size for voxel-based downsampling of the point clouds before computing the metrics.
            If set to :code:`None`, no downsampling is applied and the metrics are computed using the full point cloud
            resolution. Defaults to :code:`None`.
        optimizer: Optimizer type: :code:`"adam"` | :code:`"adam_w"` | :code:`"sgd"`. Defaults to :code:`"adam_w"`.
        profiler: Pytorch lightning profiler for performance measurements. Defaults to :code:`None`.
        save_input_dir: Path of a directory in which the model inputs should be saved as files. This option is provided
            for debugging purposes and disabled by default.
        save_intermediate_results_dir: Path of a directory in which intermediate results of the model should be saved as
            files. This option is provided for debugging purposes and disabled by default.
        seed: Integer seed to be used for seeding random processes. Defaults to :code:`None`, which means that random
            processes are not seeded.
        weight_decay: Weight decay applied by the optimizer. Defaults to :code:`0.0`.

    Attributes:
        backbone_model: Backbone of the model architecture.
        input_columns: Names of the point cloud columns expected as model input.
        prediction_finished: A dictionary storing for which of the point clouds that are currently loaded in the
            models state arrays the prediction is completed. The dictionary has two levels. The keys at the first level
            are :code:`"train"`, :code:`"val"`, :code:`"test"`, :code:`"predict"`. In the subdictionaries at the second
            level, the dataset IDs are used as keys and the values are booleans. If a dataset ID is not contained in
            the keys of the dictionary, this means that the corresponding point cloud is not loaded in the model's
            state arrays (i.e., it was already processed and unloaded in previous steps or its processing has not been
            started yet).

    Raises:
        ValueError: If the specified task is not supported by the model architecture.
        ValueError: If :code:`metrics_voxel_size` is not :code:`None` but :code:`input_files` is :code:`None`.
    """

    supported_tasks: List[Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"]] = []

    def __init__(  # pylint: disable=too-many-locals, too-many-arguments
        self,
        backbone_model: BackboneModelConfig,
        epochs: int,
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        *,
        compute_train_metrics: bool = True,
        input_files: Optional[Sequence[Union[str, Path]]] = None,
        learning_rate: float = 0.0001,
        learning_rate_scheduler: Optional[Literal["cosine_annealing", "polynomial"]] = None,
        learning_rate_scheduler_min_lr: float = 0.0,
        learning_rate_scheduler_power: float = 0.9,
        learning_rate_scheduler_warmup: int = 0,
        log_metrics_per_file: bool = False,
        metrics_device: str = "cpu",
        metrics_voxel_size: Optional[float] = None,
        optimizer: Literal["adam", "adam_w", "sgd"] = "adam_w",
        profiler: Optional[Profiler] = None,
        save_input_dir: Optional[Union[str, Path]] = None,
        save_intermediate_results_dir: Optional[Union[str, Path]] = None,
        seed: Optional[int] = None,
        weight_decay: float = 0.0,
    ):
        super().__init__()

        if task not in self.__class__.supported_tasks:
            raise ValueError(f"{self.__class__.__name__} does not support {task}.")

        if metrics_voxel_size is not None and input_files is None:
            raise ValueError("Input file paths must be provided when metrics_voxel_size is set.")

        self.save_hyperparameters(ignore=["input_files", "save_input_dir", "save_intermediate_results_dir"])

        self._input_files = input_files
        self._base_seed = seed
        self._metrics_device = metrics_device
        self._metrics_voxel_size = metrics_voxel_size
        self._profiler = profiler or PassThroughProfiler()

        backbone_architectures = {
            "u_net": UNet,
            "point_transformer_v3": PointTransformerV3,
        }

        backbone_config = asdict(backbone_model)
        self.backbone_model = backbone_architectures[backbone_config.pop("architecture")](**backbone_config)
        self.input_columns = backbone_config["input_columns"]

        self._compute_train_metrics = compute_train_metrics
        self._log_metrics_per_file = log_metrics_per_file
        self._save_input_dir = save_input_dir
        self._save_intermediate_results_dir = save_intermediate_results_dir

        self._point_cloud: Dict[str, Dict[str, PointCloud]] = {}
        # stores whether a downsampled point has received a model prediction
        self._has_prediction: Dict[str, Dict[str, np.ndarray]] = {}
        # stores whether a downsampled point was covered by the center area of any processed tile
        self._has_prediction_in_center: Dict[str, Dict[str, np.ndarray]] = {}
        self._prediction_is_upsampled: Dict[str, Dict[str, bool]] = {}
        self.prediction_finished: Dict[str, Dict[str, bool]] = {}

        self._state_array_config: Dict[str, Dict[str, Any]] = {}
        self._state_dict_config: Dict[str, Dict[str, Any]] = {}
        self._metrics = torch.nn.ModuleDict()
        self._metric_config: Dict[str, Dict[str, Any]] = {}
        self._output_columns: Dict[str, str] = {}

        self._tile_merger = DefaultTileMerger()

    def add_state_array(
        self,
        key: str,
        default: Union[int, float],
        dtype: Type,
        is_target: bool = False,
    ) -> None:
        """
        Registers a state array (i.e., an array with an entry for each point) to be created for storing model targets or
        predictions.

        Args:
            key: Unique identifier of the state array to create.
            default: Default value to be used to initialize the state array.
            dtype: Data type of the state array.
            is_target: Whether the state array is to be filled with target values that should be retrieved from the
                model input or with model predictions returned by the :code:`forward` method. If set to :code:`False`,
                the predictions for points not included in the model (i.e., points that were discarded during
                subsampling) input are automatically interpolated from the model's predictions.

        Raises:
            KeyError: If the specified key already exists.
        """

        if key in self._state_array_config:
            raise KeyError(f"Prediction state {key} already exists.")

        self._state_array_config[key] = {
            "default": default,
            "dtype": dtype,
            "is_target": is_target,
        }

        state_dict: Dict[str, Dict[str, npt.NDArray]] = {"train": {}, "val": {}, "test": {}, "predict": {}}

        setattr(self, f"state_array_{key}", state_dict)

    def add_state_dict(
        self,
        key: str,
    ) -> None:
        """
        Registers a state dictionary to be created for storing model targets or predictions for each point cloud.

        Args:
            key: Unique identifier of the state dict to create.

        Raises:
            KeyError: If the specified key already exists.
        """

        if key in self._state_dict_config:
            raise KeyError(f"Prediction state {key} already exists.")

        self._state_dict_config[key] = {}

        state_dict: Dict[str, Dict[str, npt.NDArray]] = {"train": {}, "val": {}, "test": {}, "predict": {}}

        setattr(self, f"state_dict_{key}", state_dict)

    def add_metric(
        self, key: str, metric: Union[Metric, MetricCollection], input_keys: List[str], reduce_per_dataset: bool
    ) -> None:
        """
        Registers a metric to be computed when evaluating the model.

        Args:
            key: Unique identifier of the metric.
            metric: Callable metric object that implements the metric to be computed. The metric object is cloned to
                separate the metric computation for training/validation/test data.
            input_keys: Identifiers of the state arrays that should be used as inputs for the metric computation. The
                identifiers are the keys used in :code:`add_state` and the inputs are passed in the specified order.

        Raises:
            KeyError: If the specified key already exists.
        """

        if key in self._metric_config:
            raise ValueError(f"Metric {key} already exists.")

        self._metric_config[key] = {"metric": metric, "input": input_keys, "reduce_per_dataset": reduce_per_dataset}
        # metric initialization is deffered to _initialize_metrics method
        self._metrics[key] = torch.nn.ModuleDict()

    def add_output_column(self, key: str, column_name: Optional[str] = None) -> None:
        """
        Registers a state array to be written to a point cloud column when saving the model's prediction to a file.

        Args:
            key: Unique identifier of the state array to be included in the output file.
            column_name: Name of the output column to which to write the state array. If set to :code:`None`, the key
                of the state array is used as the output column name.
        """

        self._output_columns[key] = column_name if column_name is not None else key

    def output_columns(self) -> Dict[str, str]:
        """
        Returns:
            Mapping of output column names to the state keys of the model.
        """

        return self._output_columns

    def configure_optimizers(  # type: ignore[override]
        self,
    ) -> Dict[str, Optional[Union[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, TimmScheduler]]]:
        """
        Configures the optimizer and learning rate scheduler of the model. Per default, stochastic gradient descent is
        used and the parameters of all sublayers (except for metric layers) of this class are included in the
        optimization process. If a different optimizer should be used or certain model layers should be excluded from
        the optimization (e.g., to implement layer-specific warmup or transfer learning), subclasses can overwrite this
        method.

        Returns:
            Optimizer/learning rate scheduler config.

        Raises:
            ValueError: If an invalid optimizer type is used.
        """

        parameters: List[torch.nn.parameter.Parameter] = []
        for name, submodule in self.named_children():
            if "metric" not in name:
                parameters.extend(submodule.parameters())
        optimizer_lr_scheduler: Dict[str, Any] = {}

        optimizers = {"adam": torch.optim.Adam, "adam_w": torch.optim.AdamW, "sgd": torch.optim.SGD}

        if self.hparams["optimizer"] not in optimizers:
            raise ValueError(f"Invalid optimizer: {self.hparams['optimizer']}")

        optimizer = optimizers[self.hparams["optimizer"]](
            parameters,
            lr=self.hparams["learning_rate"],
            weight_decay=self.hparams["weight_decay"],
        )

        optimizer_lr_scheduler["optimizer"] = optimizer

        learning_rate_scheduler = self.configure_learning_rate_scheduler(optimizer)
        if learning_rate_scheduler is not None:
            optimizer_lr_scheduler["lr_scheduler"] = learning_rate_scheduler

        return optimizer_lr_scheduler

    def configure_learning_rate_scheduler(
        self, optimizer: torch.optim.Optimizer
    ) -> Optional[Union[torch.optim.lr_scheduler.LRScheduler, TimmScheduler]]:
        """
        Configures the learning rate scheduler of the model. This method can be overwritten in subclasses to implement
        different scheduling policies.

        Args:
            optimizer: Optimizer to which the learning rate scheduler is applied.

        Returns:
            Learning rate scheduler object or :code:`None` if no learning rate scheduler should be used.
        """

        if self.hparams["learning_rate_scheduler"] == "cosine_annealing":
            return CosineLRScheduler(
                optimizer,
                t_initial=self.hparams["epochs"],
                lr_min=self.hparams["learning_rate_scheduler_min_lr"],
                cycle_limit=1,
                warmup_t=self.hparams["learning_rate_scheduler_warmup"],
                warmup_lr_init=0,
            )
        if self.hparams["learning_rate_scheduler"] == "polynomial":
            return PolyLRScheduler(
                optimizer,
                t_initial=self.hparams["epochs"],
                power=self.hparams["learning_rate_scheduler_power"],
                lr_min=self.hparams["learning_rate_scheduler_min_lr"],
                cycle_limit=1,
                warmup_t=self.hparams["learning_rate_scheduler_warmup"],
                warmup_lr_init=0,
            )
        return None

    def lr_scheduler_step(
        self,
        scheduler: Union[torch.optim.lr_scheduler.LRScheduler, torch.optim.lr_scheduler.ReduceLROnPlateau],
        metric: Optional[Any],
    ) -> None:
        """
        Steps the learning rate scheduler.
        """

        if isinstance(scheduler, (CosineLRScheduler, PolyLRScheduler)):
            # since PyTorch lightning starts epoch counting with zero and lr_scheduler_step is called at the end
            # of each epoch, we have to add an offset of 1
            scheduler.step(epoch=self.current_epoch + 1)
        elif isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(metric)  # type: ignore[arg-type]
        else:
            scheduler.step()

    def _limits_evaluation_batches(self) -> bool:
        """
        Returns:
            Whether the trainer evaluates only a limited number of batches of each validation dataloader, which is the
            case during sanity checking and when :code:`limit_val_batches` or :code:`fast_dev_run` is set.
        """

        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            return False
        if trainer.sanity_checking:
            return True
        # Lightning interprets integers as number of batches and floats as fraction of batches
        limit_val_batches = trainer.limit_val_batches
        return not (isinstance(limit_val_batches, float) and limit_val_batches == 1.0)

    def forward(  # pylint: disable=arguments-differ, too-many-positional-arguments
        self,
        points: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        batch: Dict[str, Union[List[str], torch.Tensor]],
        buffer_mask: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        r"""
        Forward pass of the model. Must be overwritten in subclasses to implement model-specific behaviour.

        Args:
            points: Model input points (xyz-coordinates and, optionally, additional per-point features)
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.
            batch: Dictionary containing the model inputs and during training and evaluation also targets.
                May be used to retrieve additional model inputs or add additional model targets to the output.
            buffer_mask: Boolean mask indicating which points are located in the buffer area of the input point clouds.

        Returns:
            A dictionary containing the model predictions. The keys depend on the task and the model architecture.

        Shape:
            - :attr:`points`: :math:`(N, D)`
            - :attr:`batch_indices`: :math:`(N)`
            - :attr:`point_cloud_sizes`: :math:`(B)`
            - :attr:`center_mask`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points
            | :math:`D` = number of input feature channels
            | :math:`B` = batch size
        """

        return {}

    def compute_loss(
        self,
        batch: Dict[str, Union[torch.Tensor, List[str]]],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Computes the loss for a given batch. Must be overwritten in subclasses with model-specific loss calculations.

        Args:
            batch: A dictionary containing the ground-truth information and the outputs of the forward method for the
                current batch.

        Returns: Tuple with the following elements:
            - :code:`loss`: Scalar loss value.
            - :code:`loss_dict`: Optional (if :code:`return_individual_losses` is :code:`True`): A dictionary containing
              the losses of the individual model heads. The keys of the dictionary depend on the model configuration.
        """

        device = cast(torch.Tensor, batch["points"]).device
        loss = torch.tensor(0.0, device=device, dtype=torch.float)
        loss_dict: Dict[str, torch.Tensor] = {}

        return loss, loss_dict

    def postprocess_predictions(self, batch: Dict[str, Any], batch_idx: int, dataloader_idx: int = 0) -> Dict[str, Any]:
        """
        A hook that is called during validation, testing, and prediction steps after calling the :code:`forward` and
        :code:`compute_loss`. It can be used to implement post-processing steps that need to be applied to the model
        predictions after the loss computation (e.g., argmax over segmentation logits).

        Args:
            batch: A dictionary containing the ground-truth information and the outputs of the forward method for the
                current batch (can be modified in place).
            batch_idx: Index of the input batch within the dataset.
            dataloader_idx: Index of the dataloader. During validation or sanity checking, index 0 is expected to
                correspond to the training set and index 1 to the validation set if :code:`compute_train_metrics` is
                :code:`True`. Otherwise, it is expected that there is only one dataloader.

        Returns:
            Updated batch dictionary.
        """

        return batch

    def _shared_step(  # pylint: disable=arguments-differ, too-many-locals, too-many-branches
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int, dataloader_idx: int = 0
    ) -> Optional[torch.Tensor]:
        """
        Common logic for a single training/validation/testing/prediction step.

        Args:
            batch: A dictionary representing the input batch.
            batch_idx: Index of the input batch within the dataset.
            dataloader_idx: Index of the dataloader. During validation or sanity checking, index 0 is expected to
                correspond to the training set and index 1 to the validation set if :code:`compute_train_metrics` is
                :code:`True`. Otherwise, it is expected that there is only one dataloader.

        Returns:
            Scalar loss value for the batch if the model is not in prediction stage and :code:`None` otherwise.
        """
        stage = getattr(self.trainer.state.stage, "value")

        dataset_partition = self.dataset_partition(dataloader_idx=dataloader_idx)

        if stage != "train":  # during training, no state arrays are used
            self._delete_old_state(dataset_partition)

        points = cast(torch.Tensor, batch["points"])
        if points.dtype == torch.double:
            points = points.float()  # this precision should be sufficient and allows faster computations

        # the memory caching of PyTorch does not work very well for variable-sized batches
        # thus, we have to manually empty the cache to prevent out-of-memory errors
        torch.cuda.empty_cache()

        with self._profiler.profile("forward"):
            batch.update(
                self(points, batch["batch_indices"], batch["point_cloud_sizes"], batch, batch.get("is_in_buffer"))
            )

        loss = None
        if stage in ["train", "validate", "test"] and not (stage == "validate" and dataset_partition == "train"):
            loss, loss_dict = self.compute_loss(batch)

            for key, loss_value in cast(Dict[str, torch.Tensor], loss_dict).items():
                self.log(
                    f"{dataset_partition}/loss/{key}",
                    loss_value.detach(),
                    on_step=True,
                    batch_size=len(batch["point_cloud_sizes"]),
                )

            self.log(
                f"{dataset_partition}/loss", loss.detach(), on_step=True, batch_size=len(batch["point_cloud_sizes"])
            )

        if stage != "train" or self._save_input_dir is not None:
            with self._profiler.profile("postprocess_predictions"):
                batch = self.postprocess_predictions(batch, batch_idx, dataloader_idx=dataloader_idx)

        self.save_inputs(batch, batch_idx, dataloader_idx=dataloader_idx)

        if stage != "train":
            with self._profiler.profile("prepare_predictions_for_merging"):
                batch_prepared = self.prepare_predictions_for_merging(batch, dataset_partition)

            del batch

            dataloader = cast(PanopticSegmentationLoader, self._current_dataloader(dataloader_idx=dataloader_idx))

            dataset_ids = np.unique(batch_prepared["dataset_id"], sorted=False)

            for dataset_id in dataset_ids:
                if stage == "predict":
                    full_resolution_dataset_size = len(self.load_point_cloud(dataset_partition, dataset_id))
                    downsampled_dataset_size = cast(int, dataloader.dataset_size(dataset_id))
                else:
                    full_resolution_dataset_size = cast(int, dataloader.dataset_size(dataset_id))
                    downsampled_dataset_size = int(
                        self.load_point_cloud(dataset_partition, dataset_id)["is_in_downsampled"].sum()
                    )

                if dataset_id not in self._has_prediction[dataset_partition]:
                    # initialize state and metrics if new dataset ID is encountered
                    with self._profiler.profile("initialize_state"):
                        self._initialize_state(
                            dataset_partition,
                            dataset_id,
                            full_resolution_dataset_size,
                            downsampled_dataset_size,
                        )
                        if stage != "predict":
                            self._initialize_metrics(dataset_partition, dataset_id)

            with self._profiler.profile("store_predictions"):
                self._store_predictions(batch_prepared, dataset_partition, batch_idx)

            for dataset_id in dataset_ids:
                if self.prediction_finished[dataset_partition][dataset_id]:
                    self._upsample_predictions_to_full_resolution(dataset_partition, dataset_id)

                    if stage != "predict":
                        # compute metrics if all points of a dataset received a prediction
                        self._compute_metrics(dataset_partition, dataset_id)

        return loss

    def training_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int
    ) -> torch.Tensor:
        """
        A single training step.

        Args:
            batch: A training batch.
            batch_idx: Index of the training batch.

        Returns:
            Scalar loss value for the batch.
        """

        return cast(torch.Tensor, self._shared_step(batch, batch_idx))

    def on_train_epoch_start(self) -> None:
        """Called in the training loop at the very start of the epoch."""

        if self._base_seed is not None and self.trainer.train_dataloader is not None:
            self.trainer.train_dataloader.set_seed(self._base_seed + self.trainer.current_epoch)

    def on_validation_epoch_start(self) -> None:
        """
        Called in the validation loop at the very beginning of the epoch.
        """

        self._reset_state()
        self._reset_metrics()

    def validation_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """
        A single validation step.

        Args:
            batch: A validation batch.
            batch_idx: Index of the validation batch.
            dataloader_idx: Index of the validation dataloader.

        Returns:
            Scalar loss value for the batch.
        """

        return cast(torch.Tensor, self._shared_step(batch, batch_idx, dataloader_idx=dataloader_idx))

    def on_validation_epoch_end(self) -> None:
        """Called in the validation loop at the very end of the epoch."""

        stage = getattr(self.trainer.state.stage, "value")
        if stage != "sanity_check":
            self._log_metrics("train")
            self._log_metrics("val")

    def on_test_epoch_start(self) -> None:
        """
        Called in the test loop at the very beginning of the epoch.
        """

        self._reset_state()
        self._reset_metrics()

    def test_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """
        A single test step.

        Args:
            batch: A test batch.
            batch_idx: Index of the test batch.
            dataloader_idx: Index of the test dataloader.

        Returns:
            Test loss for the batch.
        """

        return cast(torch.Tensor, self._shared_step(batch, batch_idx, dataloader_idx=dataloader_idx))

    def on_test_epoch_end(self) -> None:
        """Called in the test loop at the very end of the epoch."""

        self._log_metrics("test")

    def on_predict_epoch_start(self) -> None:
        """
        Called at the beginning of predicting.
        """

        self._reset_state()

    def predict_step(  # pylint: disable=arguments-differ
        self, batch: Dict[str, Union[torch.Tensor, List[str]]], batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """
        A single prediction step.

        Args:
            batch: A prediction batch.
            batch_idx: Index of the prediction batch.
            dataloader_idx: Index of the prediction dataloader.
        """

        self._shared_step(batch, batch_idx, dataloader_idx=dataloader_idx)

    def _initialize_state(
        self,
        dataset_partition: Literal["train", "val", "test", "predict"],
        dataset_id: str,
        full_resolution_dataset_size: int,
        downsampled_dataset_size: Optional[int] = None,
    ) -> None:
        """
        Initializes state arrays and dictionaries for storing the predictions and targets of the model for the point
        cloud that is processed next. State arrays and dictionaries can be registered via :code:`add_state_array()` and
        :code:`add_state_dict()`.

        Args:
            dataset_partition: Subset the point cloud to be processed belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            dataset_id: Unique identifier of the point cloud to be processed.
            full_resolution_dataset_size: Number of points in the full-resolution point cloud to be processed.
            downsampled_dataset_size: Number of points in the corresponding downsampled point cloud. If not specified,
                defaults to the full-resolution size.
        """

        downsampled_dataset_size = downsampled_dataset_size or full_resolution_dataset_size

        self._has_prediction[dataset_partition][dataset_id] = np.zeros((downsampled_dataset_size,), dtype=bool)
        self._has_prediction_in_center[dataset_partition][dataset_id] = np.zeros(
            (downsampled_dataset_size,), dtype=bool
        )
        self._prediction_is_upsampled[dataset_partition][dataset_id] = False
        self.prediction_finished[dataset_partition][dataset_id] = False

        for key, config in self._state_array_config.items():
            if dataset_partition == "predict" and config["is_target"]:
                continue

            state_array = getattr(self, f"state_array_{key}")

            if dataset_id in state_array[dataset_partition]:
                # the state array already has been initialized
                continue

            state_array_size = full_resolution_dataset_size if config["is_target"] else downsampled_dataset_size
            state_array[dataset_partition][dataset_id] = np.full(
                (state_array_size,), fill_value=config["default"], dtype=config["dtype"]
            )

        for key in self._state_dict_config:
            state_dict = getattr(self, f"state_dict_{key}")

            if dataset_id in state_dict[dataset_partition]:
                # the state dict already has been initialized
                continue

            state_dict[dataset_partition][dataset_id] = {}

    def _reset_state(self) -> None:
        """
        Resets state arrays and dictionaries.
        """
        self._point_cloud = {"train": {}, "val": {}, "test": {}, "predict": {}}

        self._has_prediction = {"train": {}, "val": {}, "test": {}, "predict": {}}
        self._has_prediction_in_center = {"train": {}, "val": {}, "test": {}, "predict": {}}
        self._prediction_is_upsampled = {"train": {}, "val": {}, "test": {}, "predict": {}}
        self.prediction_finished = {"train": {}, "val": {}, "test": {}, "predict": {}}

        for prefix, keys in [
            ("state_array", self._state_array_config.keys()),
            ("state_dict", self._state_dict_config.keys()),
        ]:
            for key in keys:
                setattr(self, f"{prefix}_{key}", {"train": {}, "val": {}, "test": {}, "predict": {}})

    def _delete_old_state(  # pylint: disable=too-many-branches
        self, current_dataset_partition: Literal["train", "val", "test", "predict"]
    ) -> None:
        """
        Checks for which point clouds loaded in the state arrays and dictionaries the processing has been finished and
        deletes their state as it is not needed anymore.

        Args:
            current_dataset_partition: Subset the currently processsed batch belongs to: :code:`"train"` |
                :code:`"val"` | :code:`"test"` | :code:`"predict"`. All state arrays and dictionaries corresponding to
                different subsets are deleted as they should not be needed anymore since the subsets are processed
                consecutively.

        Raises:
            RuntimeError: If a state array with incomplete predictions is encountered for a dataset whose processing
                should already be completed. Incomplete predictions are permitted during sanity checking and when the
                number of validation batches is limited, since the trainer then stops processing a subset before all
                tiles of its point clouds have been processed.
        """

        for dataset_partition in ["train", "val", "test", "predict"]:  # pylint: disable=too-many-nested-blocks
            for prefix, keys in [
                ("state_array", self._state_array_config.keys()),
                ("state_dict", self._state_dict_config.keys()),
            ]:
                for key in keys:
                    state_partition = getattr(self, f"{prefix}_{key}")
                    state_object = state_partition[dataset_partition]

                    if dataset_partition == current_dataset_partition:
                        for dataset_id in list(state_object.keys()):
                            if self.prediction_finished[dataset_partition][dataset_id]:
                                state_object.pop(dataset_id)
                    else:
                        for dataset_id in state_object:
                            if (
                                not self.prediction_finished[dataset_partition][dataset_id]
                                and not self._limits_evaluation_batches()
                            ):
                                raise RuntimeError(f"Encountered incomplete prediction state for {dataset_id}.")

                        state_partition[dataset_partition] = {}

            if dataset_partition == current_dataset_partition:
                dataset_ids = list(self.prediction_finished[dataset_partition].keys())
                for dataset_id in dataset_ids:
                    if self.prediction_finished[dataset_partition][dataset_id]:
                        self._point_cloud[dataset_partition].pop(dataset_id, None)
                        self._has_prediction[dataset_partition].pop(dataset_id)
                        self._has_prediction_in_center[dataset_partition].pop(dataset_id)
                        self._prediction_is_upsampled[dataset_partition].pop(dataset_id)
                        self.prediction_finished[dataset_partition].pop(dataset_id)
            else:
                self._point_cloud[dataset_partition] = {}
                self._has_prediction[dataset_partition] = {}
                self._has_prediction_in_center[dataset_partition] = {}
                self._prediction_is_upsampled[dataset_partition] = {}
                self.prediction_finished[dataset_partition] = {}

    def _initialize_metrics(  # pylint: disable=too-many-branches
        self,
        dataset_partition: Literal["train", "val", "test", "predict"],
        dataset_id: str,
    ) -> None:
        """
        Initializes the evaluation metrics for the point cloud to be processed next. Metrics can be registered via
        :code:`add_metric`.

        Args:
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            dataset_id: Unique identifier of the point cloud to be processed.
        """

        for metric_key, metric_config in self._metric_config.items():
            metric_module_dict = cast(torch.nn.ModuleDict, self._metrics[metric_key])
            dataset_keys = [f"{dataset_partition}/total"]
            if self._log_metrics_per_file:
                dataset_keys.append(f"{dataset_partition}/{dataset_id}")

            for dataset_key in dataset_keys:
                if dataset_key not in metric_module_dict:
                    metric_object = metric_config["metric"].clone().to(self._metrics_device)
                    metric_object.reset()
                    metric_module_dict[dataset_key] = metric_object

    def _reset_metrics(self) -> None:
        """Resets all evaluation metrics."""

        for metric_dict in self._metrics.values():
            for metric in cast(torch.nn.ModuleDict, metric_dict).values():
                cast(Metric, metric).reset()

    def _compute_metrics(self, dataset_partition: Literal["train", "val", "test", "predict"], dataset_id: str) -> None:
        """
        Updates the evaluation metrics based on the model's predictions and the corresponding targets stored in the
        state arrays. Returns immediately without updating the metrics if the processing of the point cloud is not
        completed yet.

        Args:
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            dataset_id: Unique identifier of the current point cloud.
        """

        if (dataset_partition == "train" and not self._compute_train_metrics) or dataset_partition == "predict":
            return

        if not self.prediction_finished[dataset_partition][dataset_id]:
            return

        downsampling_indices: Union[slice, npt.NDArray[np.int64]] = slice(None)
        if self._metrics_voxel_size is not None:
            xyz = self.load_point_cloud(dataset_partition, dataset_id).xyz()

            _, downsampling_indices, _ = voxel_downsampling(
                xyz, self._metrics_voxel_size, point_aggregation="nearest_neighbor"
            )

        for metric_key, metric_config in self._metric_config.items():
            metric_inputs = [
                torch.from_numpy(
                    getattr(self, f"state_array_{key}")[dataset_partition][dataset_id][downsampling_indices]
                ).to(self._metrics_device)
                for key in metric_config["input"]
            ]

            metric_kwargs = {}
            if metric_config["reduce_per_dataset"]:
                metric_kwargs["reduce"] = True

            dataset_keys = [f"{dataset_partition}/total"]
            if self._log_metrics_per_file:
                dataset_keys.append(f"{dataset_partition}/{dataset_id}")

            for dataset_key in dataset_keys:
                metric = cast(torch.nn.ModuleDict, self._metrics[metric_key])[dataset_key]
                cast(Metric, metric).update(*metric_inputs, **metric_kwargs)

    def _log_metrics(self, dataset_partition: Literal["train", "val", "test"]) -> None:
        """
        Logs metrics for the given dataset partition.

        Args:
            dataset_partition: Data subset for which the metrics should be logged: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
        """

        metrics_to_log = {}

        for metric_key, metric_dict in self._metrics.items():
            for dataset_key, metric in cast(torch.nn.ModuleDict, metric_dict).items():
                if not dataset_key.startswith(f"{dataset_partition}/"):
                    continue
                if dataset_key != f"{dataset_partition}/total" and not self._log_metrics_per_file:
                    continue

                metric_result = cast(Metric, metric).compute()

                if isinstance(metric_result, dict):
                    metrics_to_log.update({f"{dataset_key}/{key}": val for key, val in metric_result.items()})
                else:
                    metrics_to_log[f"{dataset_key}/{metric_key}"] = metric_result

        self.log_dict(metrics_to_log)

    def _current_dataloader(self, dataloader_idx: int = 0) -> Optional[PanopticSegmentationLoader]:
        """
        Returns the currently used dataloader object.

        Args:
            dataloader_idx: Index of the currently used dataloader. During validation or sanity checking, index 0
                corresponds to the training set and index 1 to the validation set if :code:`compute_train_metrics` is
                :code:`True`. Otherwise, there is only one dataloader.

        Returns:
            Dataloader object.

        Raises:
            ValueError: If no dataloader is found.
        """

        stage = getattr(self.trainer.state.stage, "value")
        dataloader = None
        if stage == "train":
            dataloader = self.trainer.train_dataloader
        if stage == "validate":
            dataloader = self.trainer.val_dataloaders[dataloader_idx]  # type: ignore[index]
        elif stage == "test":
            dataloader = self.trainer.test_dataloaders
        elif stage == "predict":
            dataloader = self.trainer.predict_dataloaders
        elif stage == "sanity_check":
            dataloader = self.trainer.val_dataloaders[dataloader_idx]  # type: ignore[index]

        if dataloader is None:
            raise ValueError(f"No dataloader was found for stage {stage} and dataloader_idx {dataloader_idx}.")

        return dataloader

    def dataset_partition(self, dataloader_idx: int) -> Literal["train", "val", "test", "predict"]:
        """
        Returns the name of the data partition currently processed by the model. During the validation or sanity
        checking stages of the model, this can be either :code:`"train"` or :code:`"val"` because the validation loop
        also includes an evaluation of the model if :code:`compute_train_metrics` is :code:`True`. In other stages, only
        the dataset partition corresponding to the stage can occur.

        Args:
            dataloader_idx: Index of the currently used dataloader. During validation or sanity checking, index 0
                corresponds to the training set and index 1 to the validation set if :code:`compute_train_metrics` is
                :code:`True`. Otherwise, there is only one dataloader.

        Returns:
            Name of the current dataset partition.
        """

        stage = getattr(self.trainer.state.stage, "value")

        # during validation we run predictions for both the validation and the training set
        if stage in ["validate", "sanity_check"]:
            stage = "train" if dataloader_idx == 0 and self._compute_train_metrics else "val"

        return stage

    def prepare_predictions_for_merging(
        self, batch: Dict[str, Any], dataset_partition: Literal["train", "val", "test", "predict"]
    ) -> Dict[str, Union[List[torch.Tensor], List[str]]]:
        """
        Prepares a batch of tile predictions and targets for tile merging. It splits the batches into the individual
        batch items and concatenates selected and non-selected points for each batch item if necessary.

        Args:
            batch: Batch containing the predictions to prepare.
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.

        Returns:
            Dictionary containing one list entry per batch item. Prediction state arrays are kept only for the selected
            input points because the remaining points are upsampled after tile merging on the full point cloud. Target
            arrays and tile coverage metadata are additionally prepared in full resolution by concatenating the selected
            and non-selected points.
        """

        output_batch = {"dataset_id": batch["dataset_id"], "tile_center": batch["tile_center"]}
        if "is_last_tile_of_dataset" in batch:
            output_batch["is_last_tile_of_dataset"] = batch["is_last_tile_of_dataset"]

        # keys which are needed for merging predictions
        predicted_keys = ["is_in_center", "indices", "downsampled_indices"]
        # keys which are needed for merging targets on the fill resolution
        full_resolution_keys = ["is_in_center", "indices"]
        for key in ["is_in_overlap", "is_in_buffer", "instance_is_swapped"]:
            if key in batch:
                predicted_keys.append(key)
                full_resolution_keys.append(key)

        for key, config in self._state_array_config.items():
            if config["is_target"]:
                if dataset_partition != "predict":
                    full_resolution_keys.append(key)
                    if self._save_intermediate_results_dir is not None:
                        predicted_keys.append(key)
            else:
                predicted_keys.append(key)

        for key in predicted_keys:
            output_batch[key] = batch[key].split(batch["point_cloud_sizes"].tolist())

        for key in full_resolution_keys:
            values_split = batch[key].split(batch["point_cloud_sizes"].tolist())
            values_not_selected_split = batch[f"{key}_not_selected"].split(
                batch["point_cloud_sizes_not_selected"].tolist()
            )
            output_batch[f"{key}_full"] = [
                torch.concatenate([val_1, val_2]) for (val_1, val_2) in zip(values_split, values_not_selected_split)
            ]

        for key in self._state_dict_config:
            # some state dictionaries only hold internal tile merging state and have no per-tile model output
            if key in batch:
                output_batch[key] = batch[key]

        return output_batch

    @staticmethod
    def interpolate_labels(  # pylint: disable=too-many-positional-arguments, too-many-locals
        labels: Dict[str, torch.Tensor],
        keys: List[str],
        coords_predicted: torch.Tensor,
        coords_not_predicted: torch.Tensor,
        batch_indices_predicted: torch.Tensor,
        batch_indices_not_predicted: torch.Tensor,
        point_cloud_sizes_predicted: torch.Tensor,
        point_cloud_sizes_not_predicted: torch.Tensor,
    ) -> Dict[str, List[torch.Tensor]]:
        r"""
        Interpolates labels by assigning the label of the closest point with a label to each point without a label.

        Args:
            labels: Dictionary containing the label tensors to interpolated.
            keys: Keys of the items in :code:`labels` for which to interpolate the labels.
            coords_predicted: Coordinates of the points for which labels exist.
            coords_not_predicted: Coordinates of the points for which to interpolate the labels.
            batch_indices_predicted: Indices indicating to which input point cloud in the batch each point with a label
                belongs.
            batch_indices_not_predicted: Indices indicating to which input point cloud in the batch each point without a
                label belongs.
            point_cloud_sizes_predicted: Number of points with labels contained in each input point cloud.
            point_cloud_sizes_not_predicted: Number of points without labels contained in each input point cloud.

        Returns:
            Dictionary with the keys specified in :code:`keys` containing the interpolated labels.

        Raises:
            KeyError: If a key specified in :code:`keys` does not exist in :code:`labels`.

        Shape:
            - :attr:`labels`: :math:`(N, ...)` for each dictionary item.
            - :attr:`coords_predicted`: :math:`(N, 3)`
            - :attr:`coords_not_predicted`: :math:`(N', 3)`
            - :attr:`batch_indices_predicted`: :math:`(N)`
            - :attr:`batch_indices_not_predicted`: :math:`(N')`
            - :attr:`point_cloud_sizes_predicted`: :math:`(B)`
            - :attr:`point_cloud_sizes_not_predicted`: :math:`(B)`
            - Output: :math:`(B, N_i + N_i', ...)` for each dictionary item.

            | where
            |
            | :math:`N` = total number of points with labels
            | :math:`N_i` = number of points with labels in the i-th point cloud
            | :math:`N'` = total number of points without labels
            | :math:`N_i'` = number of points without labels in the i-th point cloud
            | :math:`B` = batch size
        """

        interpolate_mask = point_cloud_sizes_not_predicted > 0
        interpolate_mask_predicted = interpolate_mask[batch_indices_predicted]
        interpolate_mask_not_predicted = interpolate_mask[batch_indices_not_predicted]
        point_cloud_sizes_predicted_masked = point_cloud_sizes_predicted[interpolate_mask]
        point_cloud_sizes_not_predicted_masked = point_cloud_sizes_not_predicted[interpolate_mask]
        batch_indices_predicted_masked = torch.repeat_interleave(
            torch.arange(
                len(point_cloud_sizes_predicted_masked),
                device=point_cloud_sizes_predicted_masked.device,
                dtype=torch.long,
            ),
            point_cloud_sizes_predicted_masked,
        )
        batch_indices_not_predicted_masked = torch.repeat_interleave(
            torch.arange(
                len(point_cloud_sizes_not_predicted_masked),
                device=point_cloud_sizes_not_predicted_masked.device,
                dtype=torch.long,
            ),
            point_cloud_sizes_not_predicted_masked,
        )

        # points for which no prediction was generated receive the label of their nearest neighbor
        neighbor_indices = None
        if len(batch_indices_not_predicted) > 0:
            neighbor_indices, _ = knn_search(
                coords_predicted[interpolate_mask_predicted],
                coords_not_predicted[interpolate_mask_not_predicted],
                batch_indices_predicted_masked,
                batch_indices_not_predicted_masked,
                point_cloud_sizes_predicted_masked,
                point_cloud_sizes_not_predicted_masked,
                k=1,
            )

        interpolated_output = {}

        for key in keys:
            if key not in labels:
                raise ValueError(f"Key {key} is not contained in the labels dictionary.")

            split_values = labels[key].split(point_cloud_sizes_predicted.tolist())

            if neighbor_indices is not None:
                split_values_interpolated = labels[key][interpolate_mask_predicted][neighbor_indices.flatten()].split(
                    point_cloud_sizes_not_predicted_masked.tolist()
                )
            interpolated_values = []
            idx_2 = 0
            for idx_1, val_1 in enumerate(split_values):
                if interpolate_mask[idx_1]:
                    val_2 = split_values_interpolated[idx_2]  # pylint: disable=possibly-used-before-assignment
                    interpolated_values.append(torch.concatenate([val_1, val_2]))
                    idx_2 += 1
                else:
                    interpolated_values.append(val_1)
            interpolated_output[key] = interpolated_values

        return interpolated_output

    def _store_predictions(  # pylint: disable=too-many-locals
        self,
        batch_interpolated: Dict[str, Union[List[str], List[torch.Tensor]]],
        dataset_partition: Literal["train", "val", "test", "predict"],
        batch_idx: int,
    ) -> None:
        """
        Merges the predictions and targets for the point cloud tiles in the current batch with those for the previously
        processed point cloud tiles and stores them in the corresponding state arrays.

        Args:
            batch_interpolated: Batch for which the predictions and targets are to be stored.
            dataset_partition: Subset the current point cloud belongs to: :code:`"train"` | :code:`"val"` |
                :code:`"test"` | :code:`"predict"`.
            batch_idx: Index of the input batch.
        """

        for i, dataset_id in enumerate(cast(List[str], batch_interpolated["dataset_id"])):
            point_indices = cast(torch.Tensor, batch_interpolated["downsampled_indices"][i]).detach().cpu().numpy()
            is_in_center = cast(torch.Tensor, batch_interpolated["is_in_center"][i]).detach().cpu().numpy()
            is_in_overlap_with_previous_tiles = self._has_prediction[dataset_partition][dataset_id][
                point_indices
            ].copy()
            self._has_prediction[dataset_partition][dataset_id][point_indices] = True
            self._has_prediction_in_center[dataset_partition][dataset_id][point_indices[is_in_center]] = True
            self.prediction_finished[dataset_partition][dataset_id] = cast(
                bool,
                cast(torch.Tensor, batch_interpolated["is_last_tile_of_dataset"][i]).item(),
            )

            extra_state_arrays = {}
            extra_state_dicts = {}
            for key in self._tile_merger.additional_state_arrays():
                extra_state_arrays[key] = getattr(self, f"state_array_{key}")[dataset_partition][dataset_id]
            for key in self._tile_merger.additional_state_dicts():
                extra_state_dicts[key] = getattr(self, f"state_dict_{key}")[dataset_partition][dataset_id]

            tile_dict = {key: val[i] for key, val in batch_interpolated.items()}
            for key, config in self._state_array_config.items():
                if dataset_partition == "predict" and config["is_target"]:
                    continue

                state_array = getattr(self, f"state_array_{key}")

                if config["is_target"]:
                    # targets are stored at the full resolution and are not merged by the tile merger: target state
                    # arrays are only used outside of training, where the tiles are not augmented and each point has the
                    # same target in all tiles that contain it, so the targets of all tile points can be written
                    # directly; this also ensures that points in the buffer of a tile receive their targets, even if
                    # no tile is centered on them
                    full_resolution_indices = cast(torch.Tensor, tile_dict["indices_full"]).detach().cpu().numpy()
                    targets = cast(torch.Tensor, tile_dict[f"{key}_full"]).detach().cpu().numpy()
                    state_array[dataset_partition][dataset_id][full_resolution_indices] = targets
                    continue

                # predictions are merged using the downsampled point clouds and upsampled to the full resolution later
                # by only using downsampled point indices, the non-selected points are basically "invisible" to the
                # tile merger
                state_tile_dict = tile_dict.copy()
                state_tile_dict["indices"] = tile_dict["downsampled_indices"]
                if "is_in_overlap" in state_tile_dict:
                    state_tile_dict["is_in_overlap"] = torch.from_numpy(is_in_overlap_with_previous_tiles).to(
                        cast(torch.Tensor, state_tile_dict["is_in_overlap"]).device
                    )

                with self._profiler.profile("tile_merging"):
                    state_array[dataset_partition][dataset_id] = self._tile_merger(
                        key,
                        state_array[dataset_partition][dataset_id],
                        state_tile_dict,
                        extra_state_arrays=extra_state_arrays,
                        extra_state_dicts=extra_state_dicts,
                    )

            self.save_tile_merging_intermediate_results(tile_dict, dataset_partition, dataset_id, batch_idx, i)

    def _upsample_predictions_to_full_resolution(  # pylint: disable=too-many-locals
        self, dataset_partition: Literal["train", "val", "test", "predict"], dataset_id: str
    ) -> None:
        """
        Upsamples merged predictions from voxelized points to the full-resolution point cloud.

        During tile merging, prediction state arrays are only written for points that were actually used as model
        input. This method expands the merged prediction state to all original points of the point cloud.

        All points without a prediction are assigned the prediction of their nearest neighboring point that
        has a prediction.
        """

        if self._prediction_is_upsampled[dataset_partition][dataset_id]:
            return

        point_cloud = self.load_point_cloud(dataset_partition, dataset_id)

        with self._profiler.profile("upsample_predictions"):
            xyz = point_cloud.xyz()
            downsampled_index = point_cloud["voxel_index"].to_numpy(dtype=np.int64)
            is_in_downsampled = point_cloud["is_in_downsampled"].to_numpy(dtype=bool)
            has_prediction_downsampled = self._has_prediction[dataset_partition][dataset_id]
            has_prediction_full = np.zeros(len(point_cloud), dtype=bool)
            has_prediction_full[is_in_downsampled] = has_prediction_downsampled[downsampled_index[is_in_downsampled]]

            source_prediction_indices = np.full(len(point_cloud), fill_value=-1, dtype=np.int64)
            source_prediction_indices[has_prediction_full] = downsampled_index[has_prediction_full]

            missing_indices = np.flatnonzero(~has_prediction_full)
            if missing_indices.size > 0:
                predicted_indices = np.flatnonzero(has_prediction_full)

                if predicted_indices.size == 0:
                    raise ValueError("Cannot upsample predictions: no predicted points available.")

                kd_tree = KDTree(xyz[predicted_indices])
                _, neighbor_indices = kd_tree.query(
                    xyz[missing_indices],
                    k=1,
                    workers=-1,
                )
                source_prediction_indices[missing_indices] = downsampled_index[
                    predicted_indices[np.asarray(neighbor_indices, dtype=np.intp).reshape(-1)]
                ]

            for key, config in self._state_array_config.items():
                if config["is_target"]:
                    continue

                state_array_dict = getattr(self, f"state_array_{key}")[dataset_partition]
                state_array_dict[dataset_id] = state_array_dict[dataset_id][source_prediction_indices]

            self._prediction_is_upsampled[dataset_partition][dataset_id] = True

    def load_point_cloud(self, dataset_partition: str, dataset_id: str) -> PointCloud:
        """
        Loads the point cloud with the given dataset ID if it is not yet loaded into memory.

        Args:
            dataset_partition: Subset the current tile belongs to: :code:`"train"` | :code:`"val"` | :code:`"test"` |
                :code:`"predict"`.
            dataset_id: Dataset ID of the point cloud to load.

        Returns:
            Loaded point cloud.

        Raises:
            ValueError: If input file paths are not available although loading the full point cloud is required.
            ValueError: If no file matching the dataset ID is found.
        """

        if dataset_id in self._point_cloud[dataset_partition]:
            return self._point_cloud[dataset_partition][dataset_id]

        if self._input_files is None:
            raise ValueError("Input file paths must be provided when loading full point clouds is required.")

        with self._profiler.profile("load_point_cloud"):
            current_file_path = None

            pattern_1 = rf".*{re.escape(dataset_id)}\.[a-zA-Z]+"
            pattern_2 = None

            # when using LearnFromAnyTree, the dataset IDs include the name of the subset
            if "/" in dataset_id or "\\" in dataset_id:
                dataset_dir, dataset_name = re.split(r"[\\/]", dataset_id, maxsplit=1)
                pattern_2 = rf".*[\\/]{re.escape(dataset_dir)}[\\/].*[\\/]{re.escape(dataset_name)}\.[a-zA-Z]+"

            for file_path in cast(Sequence[Union[str, Path]], self._input_files):
                matches = re.findall(pattern_1, str(file_path))
                if len(matches) == 0 and pattern_2 is not None:
                    matches = re.findall(pattern_2, str(file_path))
                if len(matches) > 0:
                    current_file_path = file_path
                    break

            if current_file_path is None:
                raise ValueError(f"Could not find point cloud {dataset_id}")

            point_cloud = read(current_file_path)

            self._point_cloud[dataset_partition][dataset_id] = point_cloud

        return point_cloud

    def save_inputs(  # pylint: disable=too-many-locals
        self, batch: Dict[str, Any], batch_idx: int, dataloader_idx: int = 0, output_format: str = "ply"
    ) -> None:
        """
        Saves model inputs to files. This method is mainly intended to be used for debugging purposes.

        Args:
            batch: An input batch.
            batch_idx: Index of the input batch.
            dataloader_idx: Index of the dataloader.
            output_format: Output file format.
        """
        if self._save_input_dir is None:
            return

        save_input_dir_path = Path(self._save_input_dir)

        stage = getattr(self.trainer.state.stage, "value")

        save_input_dir_path = save_input_dir_path / stage

        save_input_dir_path.mkdir(exist_ok=True, parents=True)
        for idx in torch.unique(batch["batch_indices"]):
            batch_item_mask = torch.nonzero(batch["batch_indices"] == idx).flatten()
            batch_item_mask_not_selected = None
            if "batch_indices_not_selected" in batch:
                batch_item_mask_not_selected = torch.nonzero(batch["batch_indices_not_selected"] == idx).flatten()

            points = batch["points"][batch_item_mask].cpu().numpy()
            is_input = np.ones(len(points), dtype=np.uint8)

            if batch_item_mask_not_selected is not None:
                points = np.concatenate(
                    [points, batch["points_not_selected"][batch_item_mask_not_selected].cpu().numpy()]
                )
                is_input = np.concatenate([is_input, np.zeros(len(batch_item_mask_not_selected), dtype=np.uint8)])

            point_cloud = PointCloud(points, columns=self.input_columns)
            point_cloud["is_input"] = is_input

            keys_to_add = ["instance_is_swapped"]
            for key, config in self._state_array_config.items():
                if config["is_target"]:
                    keys_to_add.append(key)

            if stage != "predict":
                for key in keys_to_add:
                    if key not in batch:
                        continue
                    labels = batch[key][batch_item_mask].cpu().numpy()

                    not_selected_key = f"{key}_not_selected"
                    if batch_item_mask_not_selected is not None:
                        labels = np.concatenate(
                            [labels, batch[not_selected_key][batch_item_mask_not_selected].cpu().numpy()]
                        )

                    point_cloud[key.replace("segmentation", "seg")] = labels

            point_cloud.to(save_input_dir_path / f"input_{dataloader_idx}_{batch_idx}_{idx}.{output_format}")

    def save_tile_merging_intermediate_results(  # pylint: disable=too-many-positional-arguments, too-many-locals, too-many-branches
        self,
        tile_dict: Dict[str, Any],
        dataset_partition: Literal["train", "val", "test", "predict"],
        dataset_id: str,
        batch_idx: int,
        tile_idx: int,
        output_format: str = "ply",
    ) -> None:
        """
        Saves intermediate results of the tile merging process to files. This method is mainly intended to be used for
        debugging purposes.

        Args:
            tile_dict: Dictionary containing the model inputs and outputs for the current tile.
            dataset_partition: Subset the current tile belongs to: :code:`"train"` | :code:`"val"` | :code:`"test"` |
                :code:`"predict"`.
            dataset_id: Unique identifier of the point cloud the tile belongs to.
            batch_idx: Index of the input batch.
            tile_idx: Index of the current tile within the batch.
            output_format: Output file format.
        """

        if self._save_intermediate_results_dir is None:
            return

        base_path = Path(self._save_intermediate_results_dir) / "tile_merging" / dataset_partition / dataset_id
        base_path.mkdir(exist_ok=True, parents=True)

        tile_center_output_path = base_path / f"center_{batch_idx}_{tile_idx}.{output_format}"
        tile_output_path = base_path / f"tile_{batch_idx}_{tile_idx}.{output_format}"
        tile_full_output_path = base_path / f"tile_full_{batch_idx}_{tile_idx}.{output_format}"
        merged_output_path = base_path / f"merged_{batch_idx}_{tile_idx}.{output_format}"

        point_cloud = self.load_point_cloud(dataset_partition, dataset_id)
        xyz = point_cloud.xyz()
        tile_point_indices = tile_dict["indices"].cpu().numpy()
        tile_full_point_indices = tile_dict["indices_full"].cpu().numpy()
        is_in_downsampled = point_cloud["is_in_downsampled"].to_numpy(dtype=bool)

        tile_xyz = xyz[tile_point_indices]
        tile_full_xyz = xyz[tile_full_point_indices]

        tile_point_cloud = PointCloud(tile_xyz, columns=["x", "y", "z"])
        tile_full_point_cloud = PointCloud(tile_full_xyz, columns=["x", "y", "z"])
        has_prediction = self._has_prediction[dataset_partition][dataset_id]
        merged_point_cloud = PointCloud(xyz[is_in_downsampled][has_prediction], columns=["x", "y", "z"])

        if "instance_segmentation_target" in tile_dict:
            tile_point_cloud["instance_segmentation_target"] = tile_dict["instance_segmentation_target"].cpu().numpy()
        if "instance_segmentation_target_full" in tile_dict:
            tile_full_point_cloud["instance_segmentation_target"] = (
                tile_dict["instance_segmentation_target_full"].cpu().numpy()
            )
        if "semantic_segmentation_target" in tile_dict:
            tile_point_cloud["semantic_segmentation_target"] = tile_dict["semantic_segmentation_target"].cpu().numpy()
        if "semantic_segmentation_target_full" in tile_dict:
            tile_full_point_cloud["semantic_segmentation_target"] = (
                tile_dict["semantic_segmentation_target_full"].cpu().numpy()
            )

        tile_center = tile_dict["tile_center"].cpu().numpy()

        tile_center_point = PointCloud([tile_center], columns=["x", "y"])
        tile_center_point.to(tile_center_output_path)

        for key, config in self._state_array_config.items():
            if config["is_target"]:
                continue

            state_array = getattr(self, f"state_array_{key}")

            tile_point_cloud[key] = tile_dict[key].cpu().numpy()
            merged_point_cloud[key] = state_array[dataset_partition][dataset_id][has_prediction]

        tile_point_cloud["indices"] = tile_dict["indices"].cpu().numpy()
        tile_full_point_cloud["point_indices"] = tile_dict["indices_full"].cpu().numpy()

        for key in ["is_in_overlap", "is_in_buffer", "is_in_center"]:
            if key in tile_dict:
                tile_point_cloud[key] = tile_dict[key].cpu().numpy().astype(np.uint8)
            full_key = f"{key}_full"
            if full_key in tile_dict:
                tile_full_point_cloud[key] = tile_dict[full_key].cpu().numpy().astype(np.uint8)

        if len(tile_point_cloud) > 0:
            tile_point_cloud.to(tile_output_path)
        if len(tile_full_point_cloud) > 0:
            tile_full_point_cloud.to(tile_full_output_path)
        if len(merged_point_cloud) > 0:
            merged_point_cloud.to(merged_output_path)

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """
        Hook that is called when creating model checkpoints and that can be used to add custom data to the checkpoint
        files.

        Args:
            checkpoint: The full checkpoint dictionary before it gets dumped to a file. Implementations of this hook can
                insert additional data into this dictionary.
        """

        checkpoint["model_type"] = self.__class__.__name__
