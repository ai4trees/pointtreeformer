""" Predict script. """

import hydra
from hydra.core.config_store import ConfigStore

from pointtorch_dev.config import PredictConfig
from pointtorch_dev.pipelines import predict

cs = ConfigStore.instance()
cs.store(name="default_predict_config", node=PredictConfig)


@hydra.main(version_base=None, config_path="..", config_name="predict_config")
def main(config: PredictConfig):
    """Prediction script."""

    datamodule_config = hydra.utils.instantiate(config.dataset)

    config.dataset = datamodule_config

    predict(config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
