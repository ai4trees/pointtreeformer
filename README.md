![GitHub CI](https://github.com/ai4trees/pointtreeformer/actions/workflows/main.yml/badge.svg)
![Code Coverage](coverage.svg)

# PointTreeFormer: Towards Efficient and Generalizable Tree Segmentation in 3D Point Clouds

Josafat-Mattias Burmeister, Stefan Reder Koithahn, Rico Richter, Konstantin Spieß,
Gordon Nossack, Adrian Ziupka,
Stefano Puliti, Rasmus Astrup,
Jan-Peter Mund, Jürgen Döllner

[[Paper]](https://openaccess.thecvf.com/content/WACV2027/papers/Burmeister_PointTreeFormer_Towards_Efficient_and_Generalizable_Tree_Segmentation_in_3D_Point_WACV_2027_paper.pdf) [[Checkpoints]](https://zenodo.org/records/25834667)

## Citation

If you find this project helpful, please cite our paper:

```bibtex
@InProceedings{Burmeister_2027_WACV,
    author    = {Burmeister, Josafat-Mattias and Koithahn, Stefan Reder and Richter, Rico and Spie{\ss}, Konstantin and Nossack, Gordon and Ziupka, Adrian and Puliti, Stefano and Astrup, Rasmus and Mund, Jan-Peter and D\"ollner, J\"urgen},
    title     = {PointTreeFormer: Towards Efficient and Generalizable Tree Segmentation in 3D Point Clouds},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {January},
    year      = {2027},
    pages     = {10618-10627}
}
```

## License

The project is released under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en) license (see [LICENSE](LICENSE)).

## Branches

The `main` branch of this repository contains the code from the `inference` branch with some minor bug fixes applied. We recommend using the `main` branch for applying or training our model. To reproduce the results reported in the paper exactly, please use the `inference` branch, which contains the code that was used for the evaluation inference runs whose results are reported in the paper. Model training was done with an earlier version of the code, which is provided on the `training` branch.

## Additional Repositories

PointTreeFormer builds on utilities from the following repositories:

- **[pointtorch](https://github.com/ai4trees/pointtorch)**: Used for core data structures and point cloud I/O.
- **[pointtree](https://github.com/ai4trees/pointtree)**: Used for dynamic query allocation and metric computation.

The code used for evaluating PointTreeFormer is provided in the following repositories:

- **[tree_seg_benchmark](https://github.com/ai4trees/tree_seg_benchmark)**: Code used for our main evaluation, in particular for setting up the evaluation datasets and computing the evaluation metrics.
- **[pointtree_former_evaluation](https://github.com/ai4trees/pointtree_former_evaluation)**: Additional evaluation methods, scripts, and notebooks used for the ablation studies.

## Installation

To install our code, the following steps are required:

1. Install a [PyTorch](https://pytorch.org/get-started/locally/) version compatible with your operating system and CUDA setup.
2. Install versions of [torch-cluster](https://github.com/rusty1s/pytorch_cluster) and [torch-scatter](https://github.com/rusty1s/pytorch_scatter) that are compatible with your PyTorch version.
3. Install a version of [spconv](https://github.com/traveller59/spconv) that is compatible with your PyTorch and CUDA versions.
4. Clone this repository and run the following command in its root directory:

   ```bash
   python -m pip install -e .
   ```

   To also install the development dependencies (testing, linting, type checking), use `python -m pip install -e ".[dev]"` instead.

The package contains a C++ extension that is compiled during installation. This requires a GCC- or Clang-compatible C++ compiler with OpenMP support.

## Inference

To apply our model to your own data, you can configure a local dataset. An example configuration is provided in `./configs/inference/inference.yaml`. Your dataset must have the following structure:

```
<dataset directory>/unprocessed/<train|val|test>/<point cloud files>
```

The example configuration only processes the `test` subset, so the point cloud files must be placed in `<dataset directory>/unprocessed/test/`. In the configuration file, set `dataset.directory` to `<dataset directory>` (the directory that contains the `unprocessed` folder) and fill in the remaining placeholders (checkpoint path, output directory, cache directory, and log directory).

To run inference, execute the following command in the root directory of this repository:

```bash
python ./scripts/predict.py --config-path ../configs/inference --config-name <name of configuration file>
```

## Model Training

To run the training, execute the following command in the root directory of this repository:

```bash
python ./scripts/train.py --config-path ../configs/training --config-name <name of configuration file>
```

We use [Weights & Biases](https://wandb.ai/site/) for metric logging, so you need a Weights & Biases account and must set `project_name` and `run_name` in the configuration file. To log only locally, set the environment variable `WANDB_MODE=offline`.

Several publicly available training datasets are downloaded and preprocessed automatically by our code, so no manual setup is necessary for them. To train a model on your own data, you can configure a local dataset. An example configuration is provided in `./configs/training/custom_dataset.yaml`.

The configurations used for training the models in our paper are included in the `./configs/training` folder. The directory paths in these files refer to our training environment and must be adapted to your setup. The configuration files correspond to the following trainings:

- `baseline.yaml`: Model used as the baseline in our evaluation.
- `tree_mix.yaml`: Training with the TreeMix data augmentation.
- `detailed_head.yaml`: Training with two auxiliary semantic segmentation heads (binary + detailed).
- `enlarged_dataset.yaml`: Training on the enlarged dataset (FOR-instance V2, Litchfield, Ofental, Robson Creek, Wytham Woods).
- `combined_model.yaml`: Our final model, which combines all of the previous settings.

These configuration files are compatible with the `inference` branch and they specify the data augmentations in `dataloading.transforms`. With this setting, the augmentations are applied not only to the training data but also to the validation data. On the `main` branch, augmentations can be restricted to training by specifying them in `dataloading.train_transforms` instead, as done in `./configs/training/custom_dataset.yaml`. In this case, `dataloading.transforms` should only contain the transforms that are to be applied in all stages (e.g., `translate_to_origin`).

The trained model checkpoints are available on [Zenodo](https://zenodo.org/records/25834667). Each checkpoint is named after the configuration file it was trained with (`<configuration name>_v1-<epoch>.ckpt`):

| Checkpoint | Training configuration |
| --- | --- |
| `baseline_v1-2999.ckpt` | `baseline.yaml` |
| `tree_mix_v1-2999.ckpt` | `tree_mix.yaml` |
| `detailed_head_v1-2899.ckpt` | `detailed_head.yaml` |
| `enlarged_dataset_v1-2999.ckpt` | `enlarged_dataset.yaml` |
| `combined_model_v1-2999.ckpt` | `combined_model.yaml` (our final model) |

For inference on your own data, we recommend `combined_model_v1-2999.ckpt`. To use a checkpoint, set `ckpt_path` in the inference or evaluation configuration to the path of the downloaded file.

## Evaluation

The configuration files used for the evaluation in our paper are provided in the `./configs/evaluation` and `./configs/ablation_studies` folders. To evaluate a model within this repository, run:

```bash
python ./scripts/test.py --config-path ../configs/evaluation --config-name <name of configuration file>
```

See [EVALUATION.md](EVALUATION.md) for a mapping of the configuration files to the tables and figures in our paper and for instructions on computing the reported metrics with [tree_seg_benchmark](https://github.com/ai4trees/tree_seg_benchmark).
