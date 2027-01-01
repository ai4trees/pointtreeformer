# Evaluation

The configuration files used for our evaluation are provided in the `./configs/evaluation` and `./configs/ablation_studies` folders. Missing configuration options, such as the model checkpoint path and the dataset directory, must be filled in before use. The model checkpoints are listed in the [README](README.md#model-training).

## Main Evaluation and Ablation Study

The configurations used for our main model evaluation (Tabs. 1-3 in the paper and Tabs. 11-15 in the supplementary material) and our main ablation study (Tab. 4 in the paper) are included in the `./configs/evaluation` folder:

- `1_score_based_merging_per_tile_sampling.yaml`: Baseline setting of our main ablation study, where PointTreeFormer is combined with score-based block merging and per-tile down- and upsampling.
- `2_score_based_merging_global_sampling.yaml`: Same as `1_score_based_merging_per_tile_sampling.yaml` but with global instead of per-tile down- and upsampling (used for the "GS" setting in Tab. 4 of the paper).
- `3_overlap_based_merging.yaml`: Same as `1_score_based_merging_per_tile_sampling.yaml` but with score-based block merging replaced by our overlap-based block merging (used for the "OM", "TM", "DH", and "ED" settings in Tab. 4 of the paper).
- `4_query_filtering.yaml`: Same as `3_overlap_based_merging.yaml` but with our dynamic query allocation added (used for the main evaluation of our final model in Tabs. 1-3 of the paper and Tabs. 11-15 of the supplementary material, for the "DQ" setting in Tab. 4 of the paper, and for the detailed runtime measurements in Fig. 5 of the supplementary material).

The following table lists the configuration file and model checkpoint used for each setting:

| Setting | Configuration file | Checkpoint |
| --- | --- | --- |
| Final model (Tabs. 1-3 in the paper, Tabs. 11-15 and Fig. 5 in the supplementary material) | `4_query_filtering.yaml` | `combined_model_v1-2999.ckpt` |
| Baseline (Tab. 4) | `1_score_based_merging_per_tile_sampling.yaml` | `baseline_v1-2999.ckpt` |
| GS (Tab. 4) | `2_score_based_merging_global_sampling.yaml` | `baseline_v1-2999.ckpt` |
| OM (Tab. 4) | `3_overlap_based_merging.yaml` | `baseline_v1-2999.ckpt` |
| TM (Tab. 4) | `3_overlap_based_merging.yaml` | `tree_mix_v1-2999.ckpt` |
| DH (Tab. 4) | `3_overlap_based_merging.yaml` | `detailed_head_v1-2899.ckpt` |
| ED (Tab. 4) | `3_overlap_based_merging.yaml` | `enlarged_dataset_v1-2999.ckpt` |
| DQ (Tab. 4) | `4_query_filtering.yaml` | `detailed_head_v1-2899.ckpt` |

## Ablation Study on Inference Pipeline Runtime

The configurations used for the additional runtime evaluation of our inference pipeline (Tabs. 16-17 in the supplementary material) are included in the `./configs/ablation_studies/runtime` folder. All of them use the `combined_model_v1-2999.ckpt` checkpoint:

- `1_baseline.yaml`: Baseline setting of our runtime ablation study, where PointTreeFormer is configured with score-based block merging, per-tile down- and upsampling, and a batch size of 1 ("BS=1" in Tab. 17 of the supplementary material).
- `2_global_upsampling.yaml`: Same as `1_baseline.yaml` but with global instead of per-tile down- and upsampling (used for the "GS" setting with BS=1 in Tab. 17 of the supplementary material).
- `3_batch_size_16.yaml`: Same as `2_global_upsampling.yaml` but with a batch size of 16 instead of 1 (used for the "GS" setting with BS=16 in Tab. 17 of the supplementary material).
- `4_variable_batching.yaml`: Same as `3_batch_size_16.yaml` but with variable-size batches instead of fixed-size batches (used for the "VB" setting in Tab. 17 of the supplementary material).
- `5_overlap_based.yaml`: Same as `4_variable_batching.yaml` but with overlap-based instead of score-based block merging (used for the "OM" setting in Tab. 17 of the supplementary material).
- `6_combined_model.yaml`: Same as `5_overlap_based.yaml` but using the .laz format instead of .ply for outputs (used for PointTreeFormer in Tab. 16 and Fig. 8 of the supplementary material).

## Ablation Study on Overlap-Based Block Merging

The configuration files used in our ablation study on overlap-based block merging are provided in the `./configs/ablation_studies/block_merging` folder. All of them use the `baseline_v1-2999.ckpt` checkpoint:

- `tiling_20_m_<X>_<Y>.yaml`: Used to generate per-block predictions for all ablation studies with a block width of 20 m (Tab. 5 in the paper, Figs. 10-15 in the supplementary material).
- `tiling_32_m_<X>_<Y>.yaml`: Used to generate per-block predictions for all ablation studies with a block width of 32 m (Tab. 5 in the paper, Figs. 9-10 in the supplementary material).

In both cases, predictions were generated for four different tiling origins, where `<X>` and `<Y>` indicate whether the tiling origin is offset by half the block stride along the x- and y-axis, respectively. The offset was applied by adjusting the following line of the `PanopticSegmentationDataset` class in [`_panoptic_segmentation_dataset.py`](src/pointtorch_dev/dataloading/_panoptic_segmentation_dataset.py):

```python
self.tile_origin = point_cloud.xyz()[:, :2].min(axis=0)
```

## Ablation Study on Dynamic Query Allocation

The configuration files used in our ablation study on dynamic query allocation are provided in the `./configs/ablation_studies/dynamic_query_allocation` folder. All of them use the `detailed_head_v1-2899.ckpt` checkpoint.

### Ablation Overview

- `forest_former_3d_300_queries.yaml`: Corresponds to the "fixed" setting in Tab. 7 of the paper.
- `understory_min_queries_100_max_queries_450.yaml`: Corresponds to the "understory" setting in Tab. 7 of the paper.
- `crown_top_min_queries_75_max_queries_450.yaml`: Corresponds to the "understory + treetop" setting in Tab. 7 of the paper.

### Comparison of Understory-Guided and Fixed Query Allocation

- `forest_former_3d_<N>_queries.yaml`: Correspond to the left column of Fig. 16 in the supplementary material.
- `understory_min_queries_<N>_max_queries_300.yaml`: Correspond to the middle column of Fig. 16 in the supplementary material.
- `understory_min_queries_100_max_queries_<N>.yaml`: Correspond to the right column of Fig. 16 in the supplementary material.

### Parameter Sensitivity of Understory-Guided Query Allocation

- `understory_max_height_<F>.yaml`: Correspond to the left column of Fig. 17 in the supplementary material.
- `understory_grid_size_<F>.yaml`: Correspond to the right column of Fig. 17 in the supplementary material.

Settings that are identical to a setting from Fig. 16 use the corresponding configuration listed above.

### Combined Dynamic Query Allocation

- `crown_top_min_queries_<N>_max_queries_450.yaml`: Correspond to the left column of Fig. 18 in the supplementary material.
- `crown_top_min_queries_75_max_queries_<N>.yaml`: Correspond to the right column of Fig. 18 in the supplementary material.

### Parameter Sensitivity of Combined Dynamic Query Allocation

- `crown_top_min_dist_<F>.yaml`: Correspond to the left column of Fig. 19 in the supplementary material.
- `crown_top_grid_size_<F>.yaml`: Correspond to the right column of Fig. 19 in the supplementary material.

Settings that are identical to a setting from Fig. 18 use the corresponding configuration listed above.

## Running the Evaluation

You can evaluate models directly within this repository by running:

```bash
python ./scripts/test.py --config-path ../configs/evaluation --config-name <name of configuration file>
```

For the ablation study configurations, use `--config-path ../configs/ablation_studies/<runtime|block_merging|dynamic_query_allocation>` instead.

However, the metrics reported in our paper were computed using the tools from the [tree_seg_benchmark](https://github.com/ai4trees/tree_seg_benchmark) repository (see [Evaluation Using tree_seg_benchmark](#evaluation-using-tree_seg_benchmark)). The only exceptions are the ablation studies on overlap-based block merging and dynamic query allocation, which were evaluated using the [pointtree_former_evaluation](https://github.com/ai4trees/pointtree_former_evaluation) repository. Both repositories rely on the same metric implementations from the [pointtree](https://github.com/ai4trees/pointtree) package.

## Evaluation Using tree_seg_benchmark

To run the evaluation using `tree_seg_benchmark`, the following steps are required:

**1. Install the package**

Clone the [tree_seg_benchmark](https://github.com/ai4trees/tree_seg_benchmark) repository and install the package by running the following commands:

```bash
git clone https://github.com/ai4trees/tree_seg_benchmark.git
cd tree_seg_benchmark
python -m pip install -e .
```

**2. Prepare the datasets**

Download and preprocess the benchmarking datasets by running:

```bash
python ./scripts/1_prepare_datasets.py <dataset_dir>
```

If you only want to use a subset of the evaluation datasets, you can select them with the `--datasets` option:

```bash
python ./scripts/1_prepare_datasets.py <dataset_dir> --datasets "['TreeLearn', 'LAUTx']"
```

We used the following command for preprocessing:

```bash
python ./scripts/1_prepare_datasets.py <dataset_dir> --voxel_sizes 0.01 --datasets "['ForInstanceV2', 'ForestSemantic', 'Forest3D', 'Ofental', 'LAUTx', 'Litchfield', 'RobsonCreek', 'TreeLearn', 'WythamWoodsBenchmarking']"
```

For a full documentation of the available options, run:

```bash
python ./scripts/1_prepare_datasets.py --help
```

**3. Run the model**

To run PointTreeFormer, `tree_seg_benchmark` provides the bash script `setup/pointtorch/run_pointtorch.sh`. In this script, insert your dataset directory, the experiment name, and the corresponding checkpoint path. Furthermore, create a .txt file containing the names of the point cloud files to be processed and insert its path into the script. Then run:

```bash
./setup/pointtorch/run_pointtorch.sh
```

**4. Compute evaluation metrics**

To compute the evaluation metrics for each point cloud file, run:

```bash
python ./scripts/3_compute_metrics.py compute_metrics_per_file \
  <dataset_dir> \
  <output_dir of run_pointtorch.sh>/ \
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

The values for `--algorithms` correspond to the experiment names used in the previous step. The datasets on which to evaluate the model can be selected with `--datasets`. The `--compute_semantic_segmentation_metrics` option only works for datasets that contain detailed semantic segmentation predictions and targets for the classes ground, wood, and leaf.

To compute the metrics grouped by dataset, run:

```bash
python ./scripts/3_compute_metrics.py group_metrics \
  <dataset_dir> \
  <metrics_per_file_dir> \
  <output_dir> \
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
  --exclude_duplicate_files False
```

Again, the values for `--algorithms` correspond to the experiment names used in step 3.

Similarly, you can group the metrics by acquisition platform:

```bash
python ./scripts/3_compute_metrics.py group_metrics \
  <dataset_dir> \
  <metrics_per_file_dir> \
  <output_dir> \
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
  --exclude_duplicate_files False
```

Or by forest type:

```bash
python ./scripts/3_compute_metrics.py group_metrics \
  <dataset_dir> \
  <metrics_per_file_dir> \
  <output_dir> \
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
  --exclude_duplicate_files False
```
