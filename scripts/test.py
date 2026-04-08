"""Testing script."""

from typing import Any

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from pointtorch_dev.config import EvaluationConfig
from pointtorch_dev.pipelines import (
    test_model,
    register_config_types,
    set_data_transform_types,
    set_oneformer_3d_query_initializer_types,
)

cs = ConfigStore.instance()
cs.store(name="testing", node=EvaluationConfig)
register_config_types(cs, inference=True)


@hydra.main(version_base=None, config_path="../configs", config_name="test_config")
def main(config: Any) -> None:
    """Testing script."""

    test_config: EvaluationConfig = OmegaConf.to_object(config)  # type: ignore[assignment]
    test_config = set_data_transform_types(test_config)  # type: ignore[assignment]
    test_config = set_oneformer_3d_query_initializer_types(test_config)  # type: ignore[assignment]

    test_model(test_config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
