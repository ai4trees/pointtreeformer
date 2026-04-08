"""Training script."""

from typing import Any

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from pointtorch_dev.config import TrainingConfig
from pointtorch_dev.pipelines import (
    train_model,
    register_config_types,
    set_data_transform_types,
    set_oneformer_3d_query_initializer_types,
)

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
