""" Training script. """

import hydra
from hydra.core.config_store import ConfigStore

from pointtorch_dev.config import TrainingConfig
from pointtorch_dev.pipelines import train_model

cs = ConfigStore.instance()
cs.store(name="default_train_config", node=TrainingConfig)


@hydra.main(version_base=None, config_path="..", config_name="train_config")
def main(config: TrainingConfig):
    """Training script."""

    train_model(config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
