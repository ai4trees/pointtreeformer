# PointTorch

![GitHub CI](https://github.com/josafatburmeister/pointtorch/actions/workflows/main.yml/badge.svg)
![Code Coverage](https://github.com/josafatburmeister/pointtorch/blob/main/coverage.svg)

## Installation

To install the `pointtorch_dev` package, the following steps are required:

1. Install a [PyTorch](https://pytorch.org/get-started/locally/) version compatible with your operating system and CUDA setup.
2. Install version of [torch-cluster](https://github.com/rusty1s/pytorch_cluster) and [torch-scatter](https://github.com/rusty1s/pytorch_scatter) that are compatible with your PyTorch version.
3. Clone this repository and run `python -m pip install -e .[dev,docs]` in the root directory of the repository.

## Model Training and Inference

The `pointtorch_dev` package provides command-line scripts to run model training and inference. The scripts are located in the `scripts` folder and can be configured using configuration files in YAML format. Example configuration files are porvided in the `configs` folder. The available configuration options are defined by the configuration objects of the `pointtorch_dev.config` module.

To start a model training with the example training configuration, just run:

```bash
python scripts/train.py
```

To run model training with a custom configuration file (in this example the config file is located in `pointtorch_dev/config/experiments/experiment_1.yaml`), run:

```bash
python scripts/train.py --config-path ../configs/experiments --config-name experiment_1
```

Similarly, model inference can be run using the following command:

```bash
python scripts/predict.py --config-path ../configs/experiments --config-name prediction_experiment_1
```
