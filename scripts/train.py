"""Training script."""

from typing import Any

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
import torch

from pointtorch_dev.config import TrainingConfig
from pointtorch_dev.pipelines import (
    train_model,
    register_config_types,
    set_data_transform_types,
    set_oneformer_3d_query_initializer_types,
)

# the default sharing strategy ("file_descriptor") keeps one file descriptor open in the main process per tensor
# received from a data loading worker, which can exceed the limit of open files when many workers are used
torch.multiprocessing.set_sharing_strategy("file_system")

cs = ConfigStore.instance()

cs.store(name="training", node=TrainingConfig)
register_config_types(cs, inference=False)


@hydra.main(version_base=None, config_path="../configs", config_name="train_config")
def main(config: Any) -> None:
    train_config: TrainingConfig = OmegaConf.to_object(config)  # type: ignore[assignment]

    train_config = set_data_transform_types(train_config)  # type: ignore[assignment]
    train_config = set_oneformer_3d_query_initializer_types(train_config)  # type: ignore[assignment]

    train_model(train_config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
