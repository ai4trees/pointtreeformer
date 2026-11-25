![GitHub CI](https://github.com/ai4trees/pointtreeformer/actions/workflows/main.yml/badge.svg)
![Code Coverage](https://github.com/ai4trees/pointtreeformer/blob/main/coverage.svg)

# PointTreeFormer: Towards Efficient and Generalizable Tree Segmentation in 3D Point Clouds

Josafat-Mattias Burmeister, Stefan Reder Koithahn, Rico Richter, Konstantin Spieß,
Gordon Nossack, Adrian Ziupka,
Stefano Puliti, Rasmus Astrup,
Jan-Peter Mund, Jürgen Döllner

## 📚 Citation

If you find this project helpful, please cite our paper:

```
@inproceedings{burmeister-2027,
  author = {Josafat-Mattias Burmeister and Stefan Reder Koithahn and Rico Richter and Konstantin Spie{\ss} and Gordon Nossack and Adrian Ziupka and Stefano Puliti and Rasmus Astrup and Jan-Peter Mund and Jürgen Döllner},
  booktitle = {{IEEE}/{CVF} Winter Conference on Applications of Computer Vision},
  booksubtitle = {},
  doi = {},
  pages = {},
  publisher = {{IEEE}},
  series = {},
  title = {{PointTreeFormer}: Towards Efficient and Generalizable Tree Segmentation in {3D} Point Clouds},
  year = {2027},
  volume = {},
}
```

## License

The project is released under a [Creative Commons NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en) license.

## Branches

The `inference` branch of this repository contains the code that was used for the evaluation inference runs, whose results are reported in the paper. Model training was done with an earlier version of the code, which is provided on the `training` branch.

## Additional Repositories

For the implementation of PointTreeFormer, some features from our following repositories were used:

- **[pointtorch](https://github.com/ai4trees/pointtorch)**: Contains some utilities used in the PointTreeFormer pipeline (data structures, point cloud I/O etc.)
- **[pointtree](https://github.com/ai4trees/pointtree)**: Contains some utilities used in the PointTreeFormer pipeline (query generation, metric computation)

Code that was used for evaluating PointTreeFormer is provided in the following repositories:

- **[tree_seg_benchmark](https://github.com/ai4trees/tree_seg_benchmark)**: Contains the code that was used to conduct our main evaluation. In particular, it contains code to setup the evaluation datasets and to compute the evaluation metrics.
- **[pointtree_former_evaluation](https://github.com/ai4trees/pointtree_former_evaluation)**: Contains evaluation methods, scripts and notebooks that were used to conduct the ablation studies.

## Installation

To install our code, the following steps are required:

1. Install a [PyTorch](https://pytorch.org/get-started/locally/) version compatible with your operating system and CUDA setup.
2. Install versions of [torch-cluster](https://github.com/rusty1s/pytorch_cluster) and [torch-scatter](https://github.com/rusty1s/pytorch_scatter) that are compatible with your PyTorch version.
3. Install a version of [spconv](https://github.com/traveller59/spconv) that is compatible with your PyTorch and CUDA version.
4. Install the `pointtorch` package, whith `python pip install pointtorch>=1.2.0`.
5. Run `python -m pip install -e .[dev]` in the root directory of this `pointtreeformer` repository.

## Inference

To apply our model to custom data, you can run it with a local dataset. An example configuration is provided in `./configs/inference`. Your local dataset must have the following structure:

`<base directory>/unprocessed/<train|val|test>/<point cloud files>`

The path up to `"unprocessed"` must be inserted into the config file as `dataset.directory` and the other paths in the
config (model checkpoint path, logging directory, directory in which to create the cache) must be filled in the config.

To run inference, run the following command:

```bash
python ./scripts/predict.py --config-path ../configs/inference --config-name <insert name of configuration file>
```

## Model Training

To run the training, execute the following command in the root directory of our repository:

```bash
python ./scripts/train.py --config-path ../configs/training --config-name <insert name of configuration file>
```

We use
[Weights and Biases](https://wandb.ai/site/) for metric logging. If you want to use Weights and Biases for logging, you must create an account and set the project and run name in the config file. 

The setup of training datasets is automatically done by our code, so no manual download and preprocessing of data is
necessary.

To train a custom model on your data, you can configure a local dataset. An example configuration is provided in the `./configs/training/custom_dataset.yaml` folder of this repository.

The configurations used for our model trainings are also included in the `./configs/training`. The configuration files correspond to the following trainings:

- `baseline.yaml` - Configuration used for the model used as baseline in our evaluation.
- `tree_mix` - Configuration that includes the TreeMix data augmentation.
- `detailed_head` - Configuration where two auxilliary semantic segmentation heads are used (binary + detailed).
- `enlarged_dataset` - Configuration that trains on the enlarged dataset (FOR-instance V2, Litchfield, Ofental, Robson Creek, Wytham Woods).
- `combined_model` - Configuration used to train our final model, which combines all the previous settings.

Trained model checkpoints are available on Zenodo.

## Evaluation

### Main Evaluation and Ablation Studies

The configurations used for our main model evaluation (Tabs. 1-3 in the paper and Tabs. 11-15 in the supplementary material) and our main ablation study (Tab. 4 in the paper) are included in the `./configs/evaluation` folder of this repository. The missing configuration options, such as the model checkpoint path and the dataset directory, must be inserted in the configuration files. We used the following configurations:

- `1_score_based_merging_per_tile_sampling` - Corresponds to the baseline setting of our main ablation study, where PointTreeFormer is combined with score-based block merging and per-tile down- and upsampling.
- `2_score_based_merging_global_sampling` - Same configuration as `score_based_merging_per_tile_sampling` but with global down- and upsampling instead of per-tile down- and upsampling (used for the "GS" setting in Tab. 4 of the paper).
- `3_overlap_based_merging` - Same configuration as `score_based_merging_per_tile_sampling` but with score-based block merging replaced by our block merging approach (used for the "OM", "TM", "DH", and "ED" settings in Tab. 4 and for Tab. 5 of the paper).
- `4_query_filtering` - Same configuration as `overlap_based_merging` but with our dynamic query allocation added (used for the main evaluation of our final model in Tabs. 1-3 in the paper and Tabs. 11-15 in the supplementary material, the "DQ" setting in Tab. 4 of the paper, and for the detailed runtime measurements in Fig. 5 of the supplementary material).

### Ablation Study on Inference Pipeline Runtime

The configurations used for the additional runtime evaluation of our inference pipeline (Tabs. 16-17 in the supplementary material) are included in the `./configs/ablation_studies/runtime` folder of this repository. The missing configuration options, such as the model checkpoint path and the dataset directory, must be inserted in the configuration files. We used the following configurations:

- `1_baseline` - Corresponds to the baseline setting of our runtime ablation study, where PointTreeFormer is configured with score-based block merging, per-tile down- and upsampling, and a batch size of 1 (BS=1 in Tab. 17 of the supplementary material).
- `2_global_upsampling` - Same configuration as `1_baseline` but with global down- and upsampling instead of per-tile down- and upsampling (used for the "GS" setting with BS=1 in Tab. 17 of the supplementary material).
- `3_batch_size_16` - Same configuration as `2_global_upsampling` but with batch size 16 instead of batch size 1 (used for the "GS" setting with BS=16 in Tab. 17 of the supplementary material).
- `4_variable_batching` - Same configuration as `3_batch_size_16` but with variable-size batched instead of fixed-size batches (used for the "VB" setting in Tab. 17 of the supplementary material).
- `5_overlap_based` - Same configuration as `4_variable_batching` but with overlap-based block merging instead of score-based block merging (used for the "OM" setting in Tab. 17 of the supplementary material).
- `6_combined_model` - Same configuration as `5_overlap_based` but using the .laz format for outputs instead of .ply (used for PointTreeFormer in Tab. 16 and Fig. 8 of the supplementary material).


You can directly run the evaluation within this repository, by executing:

```bash
python ./scripts/test.py --config-path ../configs/evaluation --config-name <insert name of configuration file>
```

### Ablation Study on Overlap-Based Block Merging

The configuration files used in our ablation study on the overlap-based block merging are provided in the `./configs/ablation_studies/block_merging` folder of this repository. We used the following configurations:

- `tiling_20_m_<N>.yaml`: This configuration was used to generate per-block predictions for all ablation studies that used 20 m block width (Tab. 5 in the paper, Figs. 10-15 in the supplementary material).
- `tiling_32_m_<N>.yaml`: This configuration was used to generate per-block predictions for all ablation studies that used 20 m block width (Tab. 5 in the paper, Figs. 9-10 in the supplementary material).

In both cases, predictions were generated for four different tiling origins (offset by half the block stride along the x- and/or y-axis). This was done by adjusting the following line of the `PanopticSegmentationDataset` class:

```python
self.tile_origin = point_cloud.xyz()[:, :2].min(axis=0)
```

### Ablation Study on Dynamic Query Allocation

The configuration files used in our ablation study on the dynamic query allocation are provided in the `./configs/ablation_studies/dynamic_query_allocation` folder of this repository. We used the following configurations:

#### Ablation Overview

For the ablation overview, the following configurations were used:

- `forest_former_3d_300_queries.yaml`: This configuration corresponds to the "fixed" setting in Tab. 7 in the paper.
- `understory_min_queries_100_max_queries_450.yaml`: This configuration corresponds to the "understory" setting in Tab. 7 in the paper.
- `crown_top_min_queries_75_max_queries_450.yaml`: This configuration corresponds to the "understory + treetop" setting in Tab. 7 in the paper.

#### Comparison of understory-guided query allocation with fixed-query allocation

- `forest_former_3d_<N>_queries.yaml`: These configurations correspond to the left column of Fig. 16 in the supplementary material.
- `understory_min_queries_<N>_max_queries_300.yaml`: These configurations correspond to the middle column of Fig. 16 in the supplementary material.
- `understory_min_queries_100_max_queries_<N>.yaml`: These configurations correspond to the right column of Fig. 16 in the supplementary material.

#### Paramter sensitivity of the understory-guided query allocation

- `understory_max_height_<F>.yaml`: These configurations correspond to the left column of Fig. 17 in the supplementary material.
- `understory_grid_size_<F>.yaml`: These configurations correspond to the right column of Fig. 17 in the supplementary material.

Configurations that are identical to settings from Fig. 16 use the corresponding configurations.

#### Combined dynamic query allocation

- `crown_top_min_queries_<N>_max_queries_450.yaml`: These configurations correspond to the left column of Fig. 18 in the supplementary material.
- `crown_top_min_queries_75_max_queries_<N>.yaml`: These configurations correspond to the right column of Fig. 18 in the supplementary material.

#### Paramter sensitivity of the combined dynamic query allocation

- `crown_top_min_distance_<F>.yaml`: These configurations correspond to the left column of Fig. 19 in the supplementary material.
- `crown_top_grid_size_<F>.yaml`: These configurations correspond to the right column of Fig. 19 in the supplementary material.

Configurations that are identical to settings from Fig. 18 use the corresponding configurations.

Those configs were used directly with the `pointtorch` test script, without using the `tree_seg_benchmark` setup.

### Ablation Study on Dynamic Query Allocation

The configuration files used in our additional ablation studies are provided in the `./configs/ablation_studies` folder of this repository. Those configs were used directly with the `pointtorch` test script, without using the `tree_seg_benchmark` setup.



However, the metrics reported in our paper were computed using the tools from the [tree_seg_benchmark](https://github.com/ai4trees/tree_seg_benchmark) repository.

### Evaluation using tree_seg_benchmark

To run the evaluation using `tree_seg_benchmark`, you must execute the following steps:

**1. Install the package**

Clone [tree_seg_benchmark](https://github.com/ai4trees/tree_seg_benchmark) by running `git clone https://github.com/ai4trees/tree_seg_benchmark.git`. Then, install the package by running `python -m pip install -e .` in the root directory of the repository.

**2. Prepare the datasets**

You must download and preprocess the benchmarking datasets:

```bash
python ./scripts/1_prepare_datasets.py
```

If you only want to use a subset of the evaluation datasets, you can use the `--datasets` option to select those datasets:

```bash
python ./scripts/1_prepare_datasets.py --datasets TreeLearn,LAUTx
```

We used the following command for preprocessing:

```bash
python ./scripts/1_prepare_datasets.py <dataset_dir> --voxel_sizes 0.01 --datasets "['ForInstanceV2','ForestSemantic','Forest3D','Ofental','LAUTx','Litchfield','RobsonCreek', 'TreeLearn', 'WythamWoodsBenchmarking']"
```

For a full documentation of the available config options, you can run:

```bash
python scripts/1_prepare_datasets.py --help
```

**3. Run the model**

For running the PointTreeFormer model, the tree_seg_benchmark contains a bash script in `setup/pointtorch/run_pointtorch.sh`. In this
batch script you have to insert your dataset directory, the experiment name and the corresponding checkpoint path. Furthermore, you have to create a .txt file containing the names of the point cloud files to be processed and insert its path in the script. Then run:

```bash
./run_pointtorch_batch.sh
```

**4. Compute evaluation metrics**

To compute the evaluation metrics for each point cloud file, you can run:

```batch
python scripts/3_compute_metrics.py compute_metrics_per_file \
  <dataset_dir> \
  <output_dir from run_pointtorch.sh script>/ \
  <metrics_per_file_dir> \
  --algorithms '[
    "baseline_v1",
  ]' \
  --datasets '["ForInstanceV2"]' \
  --subset val \
  --voxel_sizes '[0.01]' \
  --detection_metrics_matching_methods '["panoptic_segmentation"]' \
  --segmentation_metrics_matching_methods '["for_ai_net_coverage"]' \
  --target_invalid_instance_id 0 \
  --prediction_invalid_instance_id 0 \
  --num_repetitions 1 \
  --compute_partition_metrics False \
  --exclude_unlabeled_false_positives \
  --compute_semantic_segmentation_metrics \
  --class_to_id "{'ground': 0, 'wood': 1, 'leaf': 2}" \
  --target_class_to_id "{'ground': 1, 'wood': 2, 'leaf': 3}"
```
The settings that may be used for `algorithms` correspond to the run names from the previous script. The datasets on
which to evaluate the model can be chosen from via `--datasets`. The `--compute_semantic_segmentation_metrics` only works for datasets containing detailed semantic segmentation predictions and targets for the classes ground, wood, and leaf.

To compute the metrics grouped by Dataset, you can run:

```
python scripts/3_compute_metrics.py group_metrics \
  <dataset dir> \
  <metrics_per_file_dir> \
  <output dir> \
  --group_by Dataset \
  --algorithms '[
    "baseline_v1",
  ]' \
  --datasets '["ForInstanceV2"]' \
  --subset val \
  --voxel_sizes '[0.01]' \
  --compute_semantic_segmentation_metrics \
  --detection_metrics_matching_methods '["panoptic_segmentation"]' \
  --segmentation_metrics_matching_methods '["for_ai_net_coverage"]' \
  --num_repetitions 1 \
  --exclude_duplicate_files "False"
```

The `algorithms` setting correspond to the run names from the previous script.

Similarly, you can also group by acquisition platform or forest type:

```bash
python scripts/3_compute_metrics.py group_metrics \
  <dataset dir> \
  <metrics_per_file_dir> \
  <output dir> \
  --group_by Platform \
  --algorithms '[
    "forest_former_3d",
    "combined_model_v1",
  ]' \
  --datasets '["ForInstanceV2", "Ofental", "RobsonCreek", "Litchfield", "LAUTx", "ForestSemantic", "TreeLearn", "Forest3D", "WythamWoodsBenchmarking"]' \
  --subset test \
  --voxel_sizes '[0.01]' \
  --detection_metrics_matching_methods '["panoptic_segmentation"]' \
  --segmentation_metrics_matching_methods '["for_ai_net_coverage"]' \
  --num_repetitions 3 \
  --exclude_duplicate_files "False"
```

```bash
python scripts/3_compute_metrics.py group_metrics \
  <dataset dir> \
  <metrics_per_file_dir> \
  <output dir> \
  --group_by ForestType \
  --algorithms '[
    "forest_former_3d",
    "combined_model_v1",
  ]' \
  --datasets '["ForInstanceV2", "Ofental", "RobsonCreek", "Litchfield", "LAUTx", "ForestSemantic", "TreeLearn", "Forest3D", "WythamWoodsBenchmarking"]' \
  --subset test \
  --voxel_sizes '[0.01]' \
  --detection_metrics_matching_methods '["panoptic_segmentation"]' \
  --segmentation_metrics_matching_methods '["for_ai_net_coverage"]' \
  --num_repetitions 3 \
  --exclude_duplicate_files "False"
```