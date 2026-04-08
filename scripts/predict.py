"""Predict script."""

from typing import Any

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from pointtorch_dev.config import PredictConfig
from pointtorch_dev.pipelines import (
    predict,
    register_config_types,
    set_data_transform_types,
    set_oneformer_3d_query_initializer_types,
)

cs = ConfigStore.instance()
cs.store(name="prediction", node=PredictConfig)
register_config_types(cs, inference=True)


@hydra.main(version_base=None, config_path="../configs", config_name="predict_config")
def main(config: Any):
    """Prediction script."""

    predict_config: PredictConfig = OmegaConf.to_object(config)  # type: ignore[assignment]
    predict_config = set_data_transform_types(predict_config)  # type: ignore[assignment]
    predict_config = set_oneformer_3d_query_initializer_types(predict_config)  # type: ignore[assignment]

    predict(predict_config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
