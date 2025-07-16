"""Training script."""

import hydra
from hydra.core.config_store import ConfigStore

from pointtorch_dev.config import TrainingConfig
from pointtorch_dev.pipelines import train_model

cs = ConfigStore.instance()
cs.store(name="default_train_config", node=TrainingConfig)


@hydra.main(version_base=None, config_path="..", config_name="train_config")
def main(config: TrainingConfig):
    """Training script."""
    backbone_config = hydra.utils.instantiate(config.model.backbone_model)
    datamodule_config = hydra.utils.instantiate(config.dataset)

    config.model.backbone_model = backbone_config
    config.dataset = datamodule_config

    train_model(config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
