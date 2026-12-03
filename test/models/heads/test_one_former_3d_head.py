"""Tests for pointtorch_dev.models.heads.OneFormer3DHead."""  # pylint: disable=too-many-lines

from typing import Any, cast, Dict, Optional, List
from dataclasses import asdict

import numpy as np
import pytest
import torch

from pointtorch_dev.config import (
    OneFormer3DQueryDecoderConfig,
    OneFormer3DQueryInitializerConfig,
    LearnedQueryInitializerConfig,
    VoxelSamplingQueryInitializerConfig,
    HungarianMatcherConfig,
    SparseMatcherConfig,
    One2ManyMatcherConfig,
    CrownTopQueryInitializerConfig,
    ForestFormer3DQueryInitializerConfig,
    TreeXQueryInitializerConfig,
    TreeisoNetQueryInitializerConfig,
)
from pointtorch_dev.models.heads import OneFormer3DHead
from pointtorch_dev.losses.semantic_segmentation import loss_class_weights


@pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
class TestOneFormer3DHead:
    """Tests for pointtorch_dev.models.heads.OneFormer3DHead."""

    @pytest.fixture
    def coarse_class_to_id(self) -> Dict[str, Dict[str, int]]:
        return {"coarse": {"non-tree": 0, "tree": 1}}

    @pytest.fixture
    def model_config(self) -> Dict[str, Any]:
        return {
            "input_channels": 32,
            "class_to_id": {"terrain": 0, "stem": 1, "crown": 2},
            "voxel_size": 0.1,
            "decoder_config": OneFormer3DQueryDecoderConfig(),
            "matcher_config": HungarianMatcherConfig(),
            "max_instances": 10,
            "min_points_per_instance": 0,
            "semantic_loss_class_weight": "unweighted",
        }

    @pytest.mark.parametrize("use_iterative_prediction", (True, False))
    @pytest.mark.parametrize("non_maximum_supression", (True, False))
    @pytest.mark.parametrize("min_points_per_instance", (100, -1))
    @pytest.mark.parametrize("min_instance_score", (0.1, -1))
    @pytest.mark.parametrize("use_voxel_coordinates", (True, False))
    @pytest.mark.parametrize(
        "query_initializers",
        (
            ["learned_queries"],
            ["voxel_sampling"],
            ["crown_top"],
            ["forest_former_3d"],
            ["treeiso_net"],
            ["learned_queries", "voxel_sampling"],
        ),
    )
    def test_forward(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        use_iterative_prediction: bool,
        non_maximum_supression: bool,
        min_points_per_instance: int,
        min_instance_score: float,
        use_voxel_coordinates: bool,
        query_initializers: List[str],
        device: str,
        coarse_class_to_id: Dict[str, Dict[str, int]],
        model_config: Dict[str, Any],
    ):
        if not use_iterative_prediction:
            model_config["decoder_config"].use_iterative_prediction = False

        model_config.pop("min_points_per_instance")

        query_initializer_configs = []
        num_instance_queries = 2

        if "learned_queries" in query_initializers:
            query_initializer_configs.append(LearnedQueryInitializerConfig(num_instance_queries=num_instance_queries))
        if "voxel_sampling" in query_initializers:
            query_initializer_configs.append(VoxelSamplingQueryInitializerConfig(method="random"))
        if "crown_top" in query_initializers:
            query_initializer_configs.append(
                CrownTopQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse")
            )
        if "forest_former_3d" in query_initializers:
            query_initializer_configs.append(
                ForestFormer3DQueryInitializerConfig(num_instance_queries=num_instance_queries)
            )
        if "treeiso_net" in query_initializers:
            query_initializer_configs.append(
                TreeisoNetQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse")
            )

        coarse_class_to_id_arg: Optional[Dict[str, Dict[str, int]]] = None
        if any(initializer in query_initializers for initializer in ["forest_former_3d", "treeiso_net", "crown_top"]):
            coarse_class_to_id_arg = coarse_class_to_id

        head = OneFormer3DHead(
            query_initializers=query_initializer_configs,
            non_maximum_supression=non_maximum_supression,
            min_points_per_instance=min_points_per_instance,
            min_instance_score=min_instance_score,
            use_voxel_coordinates=use_voxel_coordinates,
            coarse_class_to_id=coarse_class_to_id_arg,
            **model_config,
        ).to(device)

        input_points = torch.tensor(
            [
                [0.01, 0, 0],
                [0.02, 0, 0],
                [2.02, 0, 0],
                [2.03, 0, 0],
                [4, 0, 0],
                [0.01, 0, 0],
                [0.02, 0, 0],
                [2.02, 0, 0],
                [2.03, 0, 0],
            ],
            dtype=torch.float,
            device=device,
        )
        backbone_features = torch.randn(
            (len(input_points), model_config["input_channels"]), dtype=torch.float, device=device
        )
        batch_indices = torch.tensor([0] * 5 + [1] * 4, dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([5, 4], dtype=torch.long, device=device)
        downsampled_point_cloud_sizes = torch.tensor([3, 2], dtype=torch.long, device=device)

        instance_embeddings = None
        semantic_labels = None

        if "forest_former_3d" in query_initializers:
            instance_embeddings = torch.randn((len(input_points), 5), dtype=torch.float, device=device)
        if any(initializer in query_initializers for initializer in ["crown_top", "forest_former_3d", "treeiso_net"]):
            semantic_labels = {"coarse": torch.ones(len(input_points), dtype=torch.long, device=device)}

        head_output = head(
            input_points,
            backbone_features,
            batch_indices,
            point_cloud_sizes,
            instance_embeddings=instance_embeddings,
            semantic_labels=semantic_labels,
        )

        assert len(head_output["semantic_segmentation"]) == point_cloud_sizes.sum()
        assert len(head_output["decoder_output"]["mask_logits"]) == len(point_cloud_sizes)
        assert len(head_output["decoder_output"]["scores"]) == len(point_cloud_sizes)

        expected_num_instance_queries = 0
        expected_num_instance_queries_is_exact = True

        if "learned_queries" in query_initializers:
            expected_num_instance_queries += num_instance_queries
        if "forest_former_3d" in query_initializers:
            expected_num_instance_queries += num_instance_queries
        if (
            "voxel_sampling" in query_initializers
            or "tree_x" in query_initializers
            or "treeiso_net" in query_initializers
        ):
            expected_num_instance_queries_is_exact = False

        for batch_idx in range(len(point_cloud_sizes)):
            if expected_num_instance_queries_is_exact:
                assert head_output["decoder_output"]["mask_logits"][batch_idx].shape == (
                    expected_num_instance_queries + len(model_config["class_to_id"]),
                    downsampled_point_cloud_sizes[batch_idx],
                )
                assert head_output["decoder_output"]["scores"][batch_idx].shape == (
                    expected_num_instance_queries + len(model_config["class_to_id"]),
                    1,
                )
            else:
                assert (
                    len(head_output["decoder_output"]["mask_logits"][batch_idx])
                    >= len(model_config["class_to_id"]) + expected_num_instance_queries
                )
                assert (
                    len(head_output["decoder_output"]["scores"][batch_idx])
                    >= len(model_config["class_to_id"]) + expected_num_instance_queries
                )
                assert (
                    head_output["decoder_output"]["mask_logits"][batch_idx].shape[1]
                    == downsampled_point_cloud_sizes[batch_idx]
                )

        np.testing.assert_array_equal(head_output["voxel_to_point"].cpu().numpy(), [0, 0, 1, 1, 2, 3, 3, 4, 4])
        assert len(head_output["point_to_voxel"]), len(head_output["voxel_to_point"].unique())

        if use_iterative_prediction:
            assert (
                len(head_output["decoder_output"]["auxiliary_outputs"])
                == asdict(model_config["decoder_config"])["num_layers"]
            )

            for idx in range(len(head_output["decoder_output"]["auxiliary_outputs"])):
                assert len(head_output["decoder_output"]["auxiliary_outputs"][idx]["mask_logits"]) == len(
                    point_cloud_sizes
                )
                assert len(head_output["decoder_output"]["auxiliary_outputs"][idx]["scores"]) == len(point_cloud_sizes)

        if "learned_queries" in query_initializers:
            assert head_output["voxel_query_indices"] is None
        else:
            assert len(head_output["voxel_query_indices"]) == len(point_cloud_sizes)

    @pytest.mark.parametrize("return_mask_probabilities", (True, False))
    @pytest.mark.parametrize("return_query_scores", (True, False))
    @pytest.mark.parametrize("max_instances", (20, 2))
    def test_get_instance_proposals(
        self,
        return_mask_probabilities: bool,
        return_query_scores: bool,
        max_instances: int,
        device: str,
        model_config: Dict[str, Any],
    ):  # pylint: disable=too-many-locals
        model_config["max_instances"] = max_instances
        model_config["min_points_per_instance"] = 3
        model_config["min_instance_score"] = 0.5
        model_config["point_score_threshold"] = 0.3
        model_config["non_maximum_supression"] = True
        model_config["instance_mask_score_normalization_threshold"] = None

        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            **model_config,
        ).to(device)

        mask_probs = [
            torch.tensor(
                [
                    [0.1, 0.9, 0.8, 0.1, 0.1, 0.1, 0.1],  # valid instance 1
                    [0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # invalid because too few points
                    [0.1, 0.9, 0.8, 0.5, 0.1, 0.1, 0.1],  # removed by NMS
                    [0.1, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1],  # valid instance 2
                    [0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9],  # removed by min_instance_score
                    [0.1] * 7,  # semantic class logits 1
                    [0.1] * 7,  # semantic class logits 2
                    [0.1] * 7,  # semantic class logits 3
                ],
                dtype=torch.float,
                device=device,
            ),
            torch.tensor(
                [
                    [0.2, 0.8, 0.9, 0.1],  # valid instance 3
                    [0.8, 0.2, 0.1, 0.9],  # valid instance 4
                    [0.1] * 4,  # semantic class logits 1
                    [0.1] * 4,  # semantic class logits 2
                    [0.1] * 4,  # semantic class logits 3
                ],
                dtype=torch.float,
                device=device,
            ),
        ]
        mask_logits = [torch.logit(prob, eps=1e-6) for prob in mask_probs]

        scores = [
            torch.tensor([[0.95], [0.6], [0.7], [0.65], [0.3], [0.9], [0.9], [0.9]], dtype=torch.float, device=device),
            torch.tensor([[0.7], [0.85], [0.9], [0.9], [0.9]], dtype=torch.float, device=device),
        ]

        num_voxels = mask_logits[0].shape[1] + mask_logits[1].shape[1]
        voxel_to_point = torch.arange(num_voxels, device=device)
        # create two points for each voxel
        voxel_to_point = torch.repeat_interleave(voxel_to_point, repeats=2)

        # convert voxel to point masks
        expected_mask_probs = [
            torch.repeat_interleave(voxel_mask, dim=-1, repeats=2).cpu().numpy() for voxel_mask in mask_probs
        ]

        oneformer_3d_output = {
            "decoder_output": {
                "mask_logits": mask_logits,
                "scores": scores,
            },
            "voxel_to_point": voxel_to_point,
        }

        batch_indices = torch.tensor(
            [0] * mask_logits[0].shape[1] * 2 + [1] * mask_logits[1].shape[1] * 2, dtype=torch.long, device=device
        )

        if max_instances == 2:
            # the two highest scoring instances are selected in the first place
            # for the first batch item, instance 1 removes instance 3 by NMS
            expected_instance_proposals = [
                [np.array([1, 2], dtype=np.int64)],
                [np.array([1, 2], dtype=np.int64), np.array([0, 3], dtype=np.int64)],
            ]
            expected_instance_scores = [[0.95], [0.6, 0.85]]
            expected_selected_query_indices = [np.array([0]), np.array([0, 1])]
        else:
            expected_instance_proposals = [
                [np.array([1, 2], dtype=np.int64), np.array([3, 4], dtype=np.int64)],
                [np.array([1, 2], dtype=np.int64), np.array([0, 3], dtype=np.int64)],
            ]
            expected_instance_scores = [[0.95, 0.59], [0.6, 0.85]]
            expected_selected_query_indices = [np.array([0, 3]), np.array([0, 1])]

        # create two points for each voxel
        expected_instance_proposals = [
            [np.concatenate((proposal * 2, proposal * 2 + 1)) for proposal in batch_proposals]
            for batch_proposals in expected_instance_proposals
        ]

        instance_masks_binary, instance_scores, selected_query_indices, instance_mask_probabilities, query_scores = (
            head.get_instance_proposals(
                oneformer_3d_output,
                batch_indices,
                return_mask_probabilities=return_mask_probabilities,
                return_query_scores=return_query_scores,
            )
        )

        for batch_idx, expected_selected_query_indices_batch in enumerate(expected_selected_query_indices):
            assert len(instance_masks_binary[batch_idx]) == len(expected_instance_proposals[batch_idx])
            assert len(instance_masks_binary[batch_idx]) == len(instance_scores[batch_idx])
            assert len(instance_masks_binary[batch_idx]) == len(selected_query_indices[batch_idx])

            sorting_indices = np.argsort(selected_query_indices[batch_idx].cpu().numpy())
            np.testing.assert_array_equal(
                selected_query_indices[batch_idx].cpu().numpy()[sorting_indices],
                expected_selected_query_indices_batch,
            )
            if return_mask_probabilities:
                assert isinstance(
                    instance_mask_probabilities[batch_idx], torch.Tensor  # pylint: disable=unsubscriptable-object
                )
                assert len(instance_masks_binary[batch_idx]) == len(
                    instance_mask_probabilities[batch_idx]  # pylint: disable=unsubscriptable-object
                )

                np.testing.assert_array_equal(
                    instance_mask_probabilities[batch_idx]  # pylint: disable=unsubscriptable-object
                    .cpu()
                    .numpy()[sorting_indices],
                    expected_mask_probs[batch_idx][expected_selected_query_indices_batch],
                )

            np.testing.assert_array_equal(
                instance_masks_binary[batch_idx].cpu().numpy()[sorting_indices],
                (expected_mask_probs[batch_idx][expected_selected_query_indices_batch] > 0.5).astype(bool),
            )
            np.testing.assert_almost_equal(
                instance_scores[batch_idx].cpu().numpy()[sorting_indices],
                expected_instance_scores[batch_idx],
                decimal=4,
            )

            if return_query_scores:
                assert query_scores[batch_idx] is not None  # pylint: disable=unsubscriptable-object

    def test_get_instance_proposals_score_normalization(  # pylint: disable=too-many-locals
        self, device: str, model_config: Dict[str, Any]
    ):
        model_config["max_instances"] = 20
        model_config["min_points_per_instance"] = 2
        model_config["min_instance_score"] = 0.5
        model_config["point_score_threshold"] = 0.3
        model_config["non_maximum_supression"] = False
        model_config["instance_mask_score_normalization_threshold"] = 0.2

        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            **model_config,
        ).to(device)

        mask_probs = [
            torch.tensor(
                [
                    [0.1, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4],  # invalid because too low mask quality
                    [0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9],  # valid instance 1
                    [0.1] * 7,  # semantic class logits 1
                    [0.1] * 7,  # semantic class logits 2
                    [0.1] * 7,  # semantic class logits 3
                ],
                dtype=torch.float,
                device=device,
            ),
            torch.tensor(
                [
                    [0.35, 0.35, 0.1, 0.1],  # invalid because too low mask quality
                    [0.1] * 4,  # semantic class logits 1
                    [0.1] * 4,  # semantic class logits 2
                    [0.1] * 4,  # semantic class logits 3
                ],
                dtype=torch.float,
                device=device,
            ),
        ]
        mask_logits = [torch.logit(prob, eps=1e-6) for prob in mask_probs]

        scores = [
            torch.tensor([0.9] * 5, dtype=torch.float, device=device).unsqueeze(1),
            torch.tensor([0.9] * 4, dtype=torch.float, device=device).unsqueeze(1),
        ]

        expected_instance_mask = np.array([True, False, False, False, False, False, True], dtype=np.int64)
        expected_quality_scores = [np.array([0.4, 0.9], dtype=np.float64), np.array([0.35], dtype=np.float64)]
        expected_instance_scores = [np.array([0.9, 0.9], dtype=np.float64), np.array([0.9], dtype=np.float64)]
        expected_query_scores = [
            quality_scores * instance_scores
            for quality_scores, instance_scores in zip(expected_quality_scores, expected_instance_scores)
        ]

        num_voxels = mask_logits[0].shape[1] + mask_logits[1].shape[1]
        batch_indices = torch.tensor(
            [0] * mask_logits[0].shape[1] + [1] * mask_logits[1].shape[1], dtype=torch.long, device=device
        )

        oneformer_3d_output = {
            "decoder_output": {
                "mask_logits": mask_logits,
                "scores": scores,
            },
            "voxel_to_point": torch.arange(num_voxels, dtype=torch.long, device=device),
        }

        instance_masks_binary, instance_scores, _, _, query_scores = head.get_instance_proposals(
            oneformer_3d_output, batch_indices, return_mask_probabilities=False, return_query_scores=True
        )

        assert len(instance_masks_binary[0]) == 1
        assert len(instance_scores[0]) == 1
        assert len(instance_masks_binary[1]) == 0
        assert len(instance_scores[1]) == 0
        np.testing.assert_array_equal(instance_masks_binary[0][0].cpu().numpy(), expected_instance_mask)
        np.testing.assert_almost_equal(instance_scores[0].cpu().numpy(), expected_query_scores[0][1], decimal=5)

        for batch_idx, expected_query_scores_batch_item in enumerate(expected_query_scores):
            assert query_scores[batch_idx] is not None  # pylint: disable=unsubscriptable-object
            np.testing.assert_almost_equal(
                cast(torch.Tensor, query_scores[batch_idx]).cpu().numpy(),  # pylint: disable=unsubscriptable-object
                expected_query_scores_batch_item,
                decimal=5,
            )

    def test_get_instance_proposals_invalid_inputs(self, device: str, model_config: Dict[str, Any]):
        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            **model_config,
        ).to(device)

        num_points = 3

        oneformer_3d_output = {
            "decoder_output": {
                "mask_logits": [torch.randn((2, num_points), dtype=torch.float, device=device)],
                "scores": [torch.randn((4, 1), dtype=torch.float, device=device)],
            },
            "voxel_to_point": torch.arange(num_points, dtype=torch.long, device=device),
        }

        batch_indices = torch.arange(num_points, dtype=torch.long, device=device)

        with pytest.raises(ValueError):
            head.get_instance_proposals(oneformer_3d_output, batch_indices)

    @pytest.mark.parametrize("matcher_type", ("hungarian", "sparse", "one2many"))
    @pytest.mark.parametrize(
        "semantic_loss, semantic_loss_exponent", (("cross_entropy", 1.0), ("focal", 2.0), ("jaccard", 2.0))
    )
    @pytest.mark.parametrize("semantic_loss_class_weight", ("unweighted", "linear"))
    @pytest.mark.parametrize("use_auxilliary_outputs", (True, False))
    @pytest.mark.parametrize(
        "compute_loss_on_point_level",
        (
            True,
            False,
        ),
    )
    @pytest.mark.parametrize("score_loss_iou_threshold", [0.5, 0.6])
    def test_compute_loss(  # pylint: disable=too-many-locals, too-many-statements, too-many-branches
        self,
        matcher_type: str,
        semantic_loss: str,
        semantic_loss_exponent: float,
        semantic_loss_class_weight: str,
        use_auxilliary_outputs: bool,
        compute_loss_on_point_level: bool,
        score_loss_iou_threshold: float,
        device: str,
        model_config: Dict[str, Any],
    ):
        semantic_loss_weight = 0.5
        instance_bce_loss_weight = 1.5
        instance_dice_loss_weight = 2.0
        instance_score_loss_weight = 0.75
        class_distribution = np.array([4, 6], dtype=np.int64)

        model_config["class_to_id"] = {"terrain": 0, "tree": 1}
        model_config["instance_bce_loss_weight"] = instance_bce_loss_weight
        model_config["instance_dice_loss_weight"] = instance_dice_loss_weight
        model_config["instance_score_loss_weight"] = instance_score_loss_weight
        model_config["semantic_loss_weight"] = semantic_loss_weight
        model_config["semantic_loss"] = semantic_loss
        model_config["semantic_loss_exponent"] = semantic_loss_exponent
        model_config["compute_loss_on_point_level"] = compute_loss_on_point_level
        model_config["semantic_loss_class_weight"] = semantic_loss_class_weight
        model_config["class_distribution"] = class_distribution
        model_config["score_loss_iou_threshold"] = score_loss_iou_threshold

        if matcher_type == "hungarian":
            model_config["matcher_config"] = HungarianMatcherConfig()
        elif matcher_type == "sparse":
            model_config["matcher_config"] = SparseMatcherConfig(topk=2)
        else:
            model_config["matcher_config"] = One2ManyMatcherConfig()

        head = OneFormer3DHead(
            query_initializers=[VoxelSamplingQueryInitializerConfig(method="stratified")],
            **model_config,
        ).to(device)

        instance_masks_probs_1 = [
            [[0.9, 0.8, 0, 0.6, 0, 0], [0.8, 0.8, 0.6, 0, 0, 0], [0, 0, 0.9, 0.9, 0, 0], [0, 0, 0, 0, 0, 0]],
            [[0.1, 0.9, 0.9, 0], [0, 0, 0, 0]],
        ]
        instance_masks_probs_2 = [
            [[0.8, 0.7, 0, 0.6, 0, 0], [0.8, 0.8, 0.6, 0, 0, 0], [0, 0, 0.9, 0.9, 0, 0], [0, 0, 0, 0, 0, 0]],
            [[0.1, 0.9, 0.9, 0], [0, 0, 0, 0]],
        ]
        instance_masks_probs_3 = [
            [[0.7, 0.6, 0, 0.6, 0, 0], [0.8, 0.8, 0.6, 0, 0, 0], [0, 0, 0.9, 0.9, 0, 0], [0, 0, 0, 0, 0, 0]],
            [[0.1, 0.9, 0.9, 0], [0, 0, 0, 0]],
        ]
        instance_mask_logits_1 = [
            torch.tensor(x, dtype=torch.float, device=device).logit(eps=1e-6) for x in instance_masks_probs_1
        ]
        instance_mask_logits_2 = [
            torch.tensor(x, dtype=torch.float, device=device).logit(eps=1e-6) for x in instance_masks_probs_2
        ]
        instance_mask_logits_3 = [
            torch.tensor(x, dtype=torch.float, device=device).logit(eps=1e-6) for x in instance_masks_probs_3
        ]

        voxel_query_indices = [
            torch.tensor([0, 1, 3, 4], dtype=torch.long, device=device),
            torch.tensor([2, 0], dtype=torch.long, device=device),
        ]

        semantic_class_probs_1 = [
            [[0.1, 0.1, 0.1, 0.1, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9, 0.1, 0.1]],
            [[0.9, 0.1, 0.1, 0.9], [0.1, 0.9, 0.9, 0.1]],
        ]
        semantic_class_probs_2 = [
            [[0.2, 0.2, 0.2, 0.2, 0.8, 0.8], [0.8, 0.8, 0.8, 0.8, 0.2, 0.2]],
            [[0.8, 0.2, 0.2, 0.8], [0.2, 0.8, 0.8, 0.2]],
        ]
        semantic_class_probs_3 = [
            [[0.3, 0.3, 0.3, 0.3, 0.7, 0.7], [0.7, 0.7, 0.7, 0.7, 0.3, 0.3]],
            [[0.7, 0.3, 0.3, 0.7], [0.3, 0.7, 0.7, 0.3]],
        ]
        semantic_class_logits_1 = [
            torch.tensor(x, dtype=torch.float, device=device).log() for x in semantic_class_probs_1
        ]
        semantic_class_logits_2 = [
            torch.tensor(x, dtype=torch.float, device=device).log() for x in semantic_class_probs_2
        ]
        semantic_class_logits_3 = [
            torch.tensor(x, dtype=torch.float, device=device).log() for x in semantic_class_probs_3
        ]

        mask_logits_1 = [
            torch.row_stack((instance_mask, semantic_mask))
            for (instance_mask, semantic_mask) in zip(instance_mask_logits_1, semantic_class_logits_1)
        ]
        mask_logits_2 = [
            torch.row_stack((instance_mask, semantic_mask))
            for (instance_mask, semantic_mask) in zip(instance_mask_logits_2, semantic_class_logits_2)
        ]
        mask_logits_3 = [
            torch.row_stack((instance_mask, semantic_mask))
            for (instance_mask, semantic_mask) in zip(instance_mask_logits_3, semantic_class_logits_3)
        ]

        target_semantic_classes = torch.tensor([1, 1, 1, 1, 0, 0, 0, 1, 1, 0], dtype=torch.long, device=device)
        target_semantic_classes = torch.repeat_interleave(target_semantic_classes, repeats=2)
        target_instance_ids = torch.tensor([0, 0, 1, 1, -1, -1] + [-1, 2, 2, -1], dtype=torch.long, device=device)
        target_instance_ids = torch.repeat_interleave(target_instance_ids, repeats=2)
        target_instance_size_ratios = [{0: 0.8, 1: 1.0}, {2: 1.0}]

        scores_1_list = [[0.9, 0.8, 0.7, 0.1, 0.9, 0.9], [0.85, 0.05, 0.9, 0.9]]
        scores_2_list = [[0.8, 0.7, 0.7, 0.1, 0.9, 0.9], [0.85, 0.05, 0.9, 0.9]]
        scores_3_list = [[0.7, 0.6, 0.7, 0.1, 0.9, 0.9], [0.85, 0.05, 0.9, 0.9]]

        scores_1 = [torch.tensor(scores, dtype=torch.float, device=device).unsqueeze(1) for scores in scores_1_list]
        scores_2 = [torch.tensor(scores, dtype=torch.float, device=device).unsqueeze(1) for scores in scores_2_list]
        scores_3 = [torch.tensor(scores, dtype=torch.float, device=device).unsqueeze(1) for scores in scores_3_list]

        num_voxels = instance_mask_logits_1[0].shape[1] + instance_mask_logits_1[1].shape[1]
        voxel_to_point = torch.arange(num_voxels, device=device)
        # create two duplicate points for each voxel
        voxel_to_point = torch.repeat_interleave(voxel_to_point, repeats=2)

        point_to_voxel = torch.arange(num_voxels, dtype=torch.long, device=device) * 2

        batch_indices = torch.tensor(
            [0] * instance_mask_logits_1[0].shape[1] * 2 + [1] * instance_mask_logits_1[1].shape[1] * 2,
            dtype=torch.long,
            device=device,
        )

        auxiliary_outputs = [
            {
                "mask_logits": mask_logits_2,
                "scores": scores_2,
            },
            {
                "mask_logits": mask_logits_3,
                "scores": scores_3,
            },
        ]

        oneformer_3d_output = {
            "semantic_segmentation": torch.cat(
                [torch.tensor(x, dtype=torch.float, device=device) for x in semantic_class_probs_1], dim=1
            ),
            "decoder_output": {
                "mask_logits": mask_logits_1,
                "scores": scores_1,
            },
            "voxel_query_indices": voxel_query_indices,
            "voxel_to_point": voxel_to_point,
            "point_to_voxel": point_to_voxel,
        }
        if use_auxilliary_outputs:
            oneformer_3d_output["decoder_output"]["auxiliary_outputs"] = auxiliary_outputs

        loss = head.compute_loss(
            oneformer_3d_output,
            target_semantic_classes,
            target_instance_ids,
            target_instance_size_ratios,
            batch_indices,
        )

        if semantic_loss_class_weight != "unweighted":
            expected_class_weights = loss_class_weights(semantic_loss_class_weight, class_distribution).numpy()
        else:
            expected_class_weights = np.ones(len(model_config["class_to_id"]), dtype=np.float32)
        expected_point_weights = expected_class_weights[target_semantic_classes[point_to_voxel].cpu().numpy()]

        if semantic_loss == "cross_entropy":
            expected_semantic_loss_1 = (
                -np.log(np.full((num_voxels,), fill_value=0.9, dtype=np.float32)) * expected_point_weights
            ).mean()
            expected_semantic_loss_2 = (
                -np.log(np.full((num_voxels,), fill_value=0.8, dtype=np.float32)) * expected_point_weights
            ).mean()
            expected_semantic_loss_3 = (
                -np.log(np.full((num_voxels,), fill_value=0.7, dtype=np.float32)) * expected_point_weights
            ).mean()
        elif semantic_loss == "focal":
            expected_semantic_loss_1 = (
                (0.1**2) * -np.log(np.full((num_voxels,), fill_value=0.9, dtype=np.float32)) * expected_point_weights
            ).mean()
            expected_semantic_loss_2 = (
                (0.2**2) * -np.log(np.full((num_voxels,), fill_value=0.8, dtype=np.float32)) * expected_point_weights
            ).mean()
            expected_semantic_loss_3 = (
                (0.3**2) * -np.log(np.full((num_voxels,), fill_value=0.7, dtype=np.float32)) * expected_point_weights
            ).mean()
        else:
            expected_semantic_loss_1 = np.array(
                [
                    (1 - 0.9 * 4 / ((0.9**2 + 1 - 0.9) * 4 + (0.1**2 * 6))) * expected_class_weights[0],
                    (1 - 0.9 * 6 / ((0.9**2 + 1 - 0.9) * 6 + (0.1**2 * 4))) * expected_class_weights[1],
                ]
            ).mean()

            expected_semantic_loss_2 = np.array(
                [
                    (1 - 0.8 * 4 / ((0.8**2 + 1 - 0.8) * 4 + (0.2**2 * 6))) * expected_class_weights[0],
                    (1 - 0.8 * 6 / ((0.8**2 + 1 - 0.8) * 6 + (0.2**2 * 4))) * expected_class_weights[1],
                ]
            ).mean()

            expected_semantic_loss_3 = np.array(
                [
                    (1 - 0.7 * 4 / ((0.7**2 + 1 - 0.7) * 4 + (0.3**2 * 6))) * expected_class_weights[0],
                    (1 - 0.7 * 6 / ((0.7**2 + 1 - 0.7) * 6 + (0.3**2 * 4))) * expected_class_weights[1],
                ]
            ).mean()

        expected_bce_losses_1 = [
            -np.log(
                np.array([0.9, 0.8, 1, 0.4, 1, 1] + [0.8, 0.8, 1, 0.4, 1, 1] + [1, 1, 0.9, 0.9, 1, 1], dtype=np.float32)
            ),
            -np.log(np.array([0.9, 0.9, 0.9, 1], dtype=np.float32)),
        ]
        expected_bce_losses_2 = [
            -np.log(
                np.array([0.8, 0.7, 1, 0.4, 1, 1] + [0.8, 0.8, 1, 0.4, 1, 1] + [1, 1, 0.9, 0.9, 1, 1], dtype=np.float32)
            ),
            -np.log(np.array([0.9, 0.9, 0.9, 1], dtype=np.float32)),
        ]
        expected_bce_losses_3 = [
            -np.log(
                np.array([0.7, 0.6, 1, 0.4, 1, 1] + [0.8, 0.8, 1, 0.4, 1, 1] + [1, 1, 0.9, 0.9, 1, 1], dtype=np.float32)
            ),
            -np.log(np.array([0.9, 0.9, 0.9, 1], dtype=np.float32)),
        ]
        expected_dice_losses_1 = [
            (
                1
                - np.array(
                    [
                        2 * (0.9 + 0.8) / (2 + 0.9 + 0.8 + 0.6),
                        2 * (0.8 + 0.8) / (2 + 0.8 + 0.8 + 0.6),
                        2 * (0.9 + 0.9) / (2 + 0.9 + 0.9),
                    ],
                    dtype=np.float32,
                )
            ),
            (1 - np.array([2 * (0.9 + 0.9) / (2 + 0.9 + 0.9 + 0.1)], dtype=np.float32)),
        ]
        expected_dice_losses_2 = [
            (
                1
                - np.array(
                    [
                        2 * (0.8 + 0.7) / (2 + 0.8 + 0.7 + 0.6),
                        2 * (0.8 + 0.8) / (2 + 0.8 + 0.8 + 0.6),
                        2 * (0.9 + 0.9) / (2 + 0.9 + 0.9),
                    ],
                    dtype=np.float32,
                )
            ),
            (1 - np.array([2 * (0.9 + 0.9) / (2 + 0.9 + 0.9 + 0.1)], dtype=np.float32)),
        ]
        expected_dice_losses_3 = [
            (
                1
                - np.array(
                    [
                        2 * (0.7 + 0.6) / (2 + 0.7 + 0.6 + 0.6),
                        2 * (0.8 + 0.8) / (2 + 0.8 + 0.8 + 0.6),
                        2 * (0.9 + 0.9) / (2 + 0.9 + 0.9),
                    ],
                    dtype=np.float32,
                )
            ),
            (1 - np.array([2 * (0.9 + 0.9) / (2 + 0.9 + 0.9 + 0.1)], dtype=np.float32)),
        ]

        ious = [
            np.array(
                [
                    4 / (2 + 4 / target_instance_size_ratios[0][0]),
                    4 / (2 + 4 / target_instance_size_ratios[0][0]),
                    4 / 4 / target_instance_size_ratios[0][1],
                ],
                dtype=np.float32,
            ),
            np.array([4 / (4 / target_instance_size_ratios[1][2])], dtype=np.float32),
        ]
        expected_score_losses_1 = [(np.array([0.9, 0.8, 0.7]) - ious[0]) ** 2, (np.array([0.85]) - ious[1]) ** 2]
        expected_score_losses_2 = [(np.array([0.8, 0.7, 0.7]) - ious[0]) ** 2, (np.array([0.85]) - ious[1]) ** 2]
        expected_score_losses_3 = [(np.array([0.7, 0.6, 0.7]) - ious[0]) ** 2, (np.array([0.85]) - ious[1]) ** 2]

        if score_loss_iou_threshold == 0.6:
            # the first two instances of the first batch item have IoUs below 0.6 and are not included in the score loss
            # if the IoU threshold is raised to 0.6
            expected_score_losses_1[0] = expected_score_losses_1[0][2:]
            expected_score_losses_2[0] = expected_score_losses_2[0][2:]
            expected_score_losses_3[0] = expected_score_losses_3[0][2:]

        expected_losses = [
            {
                "semantic": expected_semantic_loss_1,
                "bce": expected_bce_losses_1,
                "dice": expected_dice_losses_1,
                "score": expected_score_losses_1,
            }
        ]
        if use_auxilliary_outputs:
            expected_losses.extend(
                [
                    {
                        "semantic": expected_semantic_loss_2,
                        "bce": expected_bce_losses_2,
                        "dice": expected_dice_losses_2,
                        "score": expected_score_losses_2,
                    },
                    {
                        "semantic": expected_semantic_loss_3,
                        "bce": expected_bce_losses_3,
                        "dice": expected_dice_losses_3,
                        "score": expected_score_losses_3,
                    },
                ]
            )
        expected_loss = {
            "semantic": np.array(0, dtype=np.float32),
            "bce": np.array(0, dtype=np.float32),
            "dice": np.array(0, dtype=np.float32),
            "score": np.array(0, dtype=np.float32),
        }

        for item in expected_losses:
            if matcher_type == "hungarian":
                # remove second match for first instance since Hungarian matcher matches only one query to each target
                item["bce"][0] = np.concatenate((item["bce"][0][:6], item["bce"][0][12:]))
                item["dice"][0] = item["dice"][0][[0, 2]]
                if score_loss_iou_threshold != 0.6:
                    item["score"][0] = item["score"][0][[0, 2]]

            expected_loss["semantic"] += item["semantic"]
            expected_loss["bce"] += np.mean([loss.mean() for loss in item["bce"]])
            expected_loss["dice"] += np.mean([loss.mean() for loss in item["dice"]])
            expected_loss["score"] += np.mean([loss.mean() for loss in item["score"]])

        expected_loss = (
            semantic_loss_weight * expected_loss["semantic"]
            + instance_bce_loss_weight * expected_loss["bce"]
            + instance_dice_loss_weight * expected_loss["dice"]
            + instance_score_loss_weight * expected_loss["score"]
        )

        assert expected_loss == pytest.approx(loss.item(), abs=1e-4)

    @pytest.mark.parametrize("pass_selected_instance_ids", (True, False))
    def test_get_instance_masks(self, pass_selected_instance_ids: bool, device: str, model_config: Dict[str, Any]):
        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            **model_config,
        ).to(device)

        instance_ids = torch.tensor([0, 1, 0, -1, 2, 2, -1], dtype=torch.long, device=device)

        selected_instance_ids = torch.tensor([0, 2], dtype=torch.long, device=device)

        instance_masks, unique_instance_ids = head.get_instance_masks(
            instance_ids, selected_instance_ids=selected_instance_ids if pass_selected_instance_ids else None
        )

        expected_instance_masks = np.array(
            [
                [True, False, True, False, False, False, False],
                [False, True, False, False, False, False, False],
                [False, False, False, False, True, True, False],
            ],
            dtype=bool,
        )
        expected_unique_instance_ids = np.array([0, 1, 2])

        if pass_selected_instance_ids:
            expected_instance_masks = expected_instance_masks[selected_instance_ids.cpu().numpy()]
            np.testing.assert_array_equal(selected_instance_ids.cpu().numpy(), unique_instance_ids.cpu().numpy())
        else:
            np.testing.assert_array_equal(expected_unique_instance_ids, unique_instance_ids.cpu().numpy())

        np.testing.assert_array_equal(expected_instance_masks, instance_masks.cpu().numpy())

    @pytest.mark.parametrize("valid_target_instances", (True, False))
    def test_compute_loss_without_instance_predictions(  # pylint: disable=too-many-locals
        self,
        valid_target_instances: bool,
        device: str,
        model_config: Dict[str, Any],
    ):
        model_config["class_to_id"] = {"terrain": 0, "tree": 1}

        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            **model_config,
        ).to(device)

        mask_probs = [
            torch.tensor([[0.1, 0.9, 0.9, 0.1], [0.9, 0.1, 0.1, 0.9]], dtype=torch.float, device=device),
            torch.tensor([[0.1, 0.9], [0.9, 0.1]], dtype=torch.float, device=device),
        ]
        mask_logits = [x.log() for x in mask_probs]

        scores = [
            torch.tensor([0.9, 0.8], dtype=torch.float, device=device).unsqueeze(1),
            torch.tensor([0.9], dtype=torch.float, device=device).unsqueeze(1),
        ]

        voxel_query_indices = [
            torch.tensor([], dtype=torch.long, device=device),
            torch.tensor([], dtype=torch.long, device=device),
        ]

        num_voxels = mask_logits[0].shape[1] + mask_logits[1].shape[1]
        voxel_to_point = torch.arange(num_voxels, dtype=torch.long, device=device)
        point_to_voxel = torch.arange(num_voxels, dtype=torch.long, device=device)

        oneformer_3d_output = {
            "decoder_output": {
                "mask_logits": mask_logits,
                "scores": scores,
            },
            "voxel_query_indices": voxel_query_indices,
            "voxel_to_point": voxel_to_point,
            "point_to_voxel": point_to_voxel,
        }

        target_semantic_classes = torch.tensor([1, 0, 0, 1, 1, 0], dtype=torch.long, device=device)
        if valid_target_instances:
            target_instance_ids = torch.tensor([-1, 0, 0, 0, -1, -1], dtype=torch.long, device=device)
            target_instance_size_ratios = [{0: 0.75}, {}]
        else:
            target_instance_ids = torch.tensor([-1, -1, -1, -1, -1, -1], dtype=torch.long, device=device)
            target_instance_size_ratios = [{}, {}]

        batch_indices = torch.tensor([0] * 4 + [1] * 2, dtype=torch.long, device=device)

        loss = head.compute_loss(
            oneformer_3d_output,
            target_semantic_classes,
            target_instance_ids,
            target_instance_size_ratios,
            batch_indices,
        )

        expected_semantic_loss = -np.log(0.9)

        assert expected_semantic_loss == pytest.approx(loss.item(), abs=1e-4)

    def test_loss_no_valid_instances(
        self, device: str, model_config: Dict[str, Any]
    ):  # pylint: disable=too-many-locals
        num_instance_queries = 3
        num_classes = 2
        num_voxels = 4
        model_config["class_to_id"] = {"terrain": 0, "tree": 1}
        model_config["instance_bce_loss_weight"] = 0
        model_config["instance_dice_loss_weight"] = 0
        model_config["instance_score_loss_weight"] = 1
        model_config["semantic_loss_weight"] = 0
        model_config["matcher_config"] = HungarianMatcherConfig()

        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            **model_config,
        ).to(device)

        mask_logits = [
            torch.full(
                (num_instance_queries + num_classes, num_voxels), fill_value=0.5, dtype=torch.float, device=device
            ).log(),
        ]

        scores = [
            torch.tensor([0.1, 0.2, 0.05], dtype=torch.float, device=device).unsqueeze(1),
        ]

        voxel_query_indices = [
            torch.tensor([0, 1, 2], dtype=torch.long, device=device),
        ]

        voxel_to_point = torch.arange(num_voxels, dtype=torch.long, device=device)
        point_to_voxel = torch.arange(num_voxels, dtype=torch.long, device=device)

        oneformer_3d_output = {
            "decoder_output": {
                "mask_logits": mask_logits,
                "scores": scores,
            },
            "voxel_query_indices": voxel_query_indices,
            "voxel_to_point": voxel_to_point,
            "point_to_voxel": point_to_voxel,
        }

        target_semantic_classes = torch.tensor([1, 0, 0, 1], dtype=torch.long, device=device)
        target_instance_ids = torch.tensor([0, -1, -1, 0], dtype=torch.long, device=device)
        target_instance_size_ratios = [{0: 0.5}]

        batch_indices = torch.tensor([0] * num_voxels, dtype=torch.long, device=device)

        loss = head.compute_loss(
            oneformer_3d_output,
            target_semantic_classes,
            target_instance_ids,
            target_instance_size_ratios,
            batch_indices,
        )

        expected_score_loss = 0

        assert expected_score_loss == pytest.approx(loss.item(), abs=1e-4)

    @pytest.mark.parametrize("matcher_type", ("hungarian", "sparse", "one2many"))
    @pytest.mark.parametrize("compute_loss_on_point_level", (True, False))
    def test_loss_ignores_unlabeled_instance_ids(  # pylint:: disable=too-many-locals
        self,
        matcher_type: str,
        compute_loss_on_point_level: bool,
        device: str,
        model_config: Dict[str, Any],
    ):
        unlabeled_instance_id = -2
        model_config["class_to_id"] = {"tree": 0}
        model_config["compute_loss_on_point_level"] = compute_loss_on_point_level
        model_config["semantic_loss_weight"] = 0
        model_config["instance_bce_loss_weight"] = 1
        model_config["instance_dice_loss_weight"] = 0
        model_config["instance_score_loss_weight"] = 1

        if matcher_type == "hungarian":
            model_config["matcher_config"] = HungarianMatcherConfig()
            voxel_query_indices = None
        elif matcher_type == "sparse":
            model_config["matcher_config"] = SparseMatcherConfig(topk=2)
            voxel_query_indices = [torch.tensor([0, 0], dtype=torch.long, device=device)]
        else:
            model_config["matcher_config"] = One2ManyMatcherConfig()
            voxel_query_indices = [torch.tensor([0, 0], dtype=torch.long, device=device)]

        head = OneFormer3DHead(
            query_initializers=[VoxelSamplingQueryInitializerConfig(method="stratified")],
            unlabeled_instance_id=unlabeled_instance_id,
            **model_config,
        ).to(device)

        instance_mask_probs = torch.tensor(
            [
                [0.9, 0.9],
                [0.8, 1e-6],
            ],
            dtype=torch.float,
            device=device,
        )
        semantic_class_logits = torch.zeros((1, 2), dtype=torch.float, device=device)
        mask_logits = torch.row_stack((instance_mask_probs.logit(eps=1e-6), semantic_class_logits))
        scores = torch.tensor([[0.25], [0.75], [1.0]], dtype=torch.float, device=device)

        oneformer_3d_output = {
            "decoder_output": {
                "mask_logits": [mask_logits],
                "scores": [scores],
            },
            "voxel_query_indices": voxel_query_indices,
            "voxel_to_point": torch.arange(2, dtype=torch.long, device=device),
            "point_to_voxel": torch.arange(2, dtype=torch.long, device=device),
        }

        target_semantic_classes = torch.zeros(2, dtype=torch.long, device=device)
        target_instance_ids = torch.tensor([0, unlabeled_instance_id], dtype=torch.long, device=device)
        target_instance_size_ratios = [{0: 1.0}]
        batch_indices = torch.zeros(2, dtype=torch.long, device=device)

        loss = head.compute_loss(
            oneformer_3d_output,
            target_semantic_classes,
            target_instance_ids,
            target_instance_size_ratios,
            batch_indices,
        )

        if matcher_type == "hungarian":
            # Hungarian matching selects the lowest-cost query, while sparse and one-to-many matching are constrained
            # by voxel-query membership and keep both queries.
            expected_bce_loss = -np.log(0.9)
            expected_score_loss = (0.25 - 1) ** 2
        elif matcher_type == "sparse":
            expected_bce_loss = (-np.log(0.9) + -np.log(0.8)) / 2
            expected_score_loss = ((0.25 - 1) ** 2 + (0.75 - 1) ** 2) / 2
        else:
            expected_bce_loss = (-np.log(0.9) + -np.log(0.8)) / 2
            expected_score_loss = ((0.25 - 1) ** 2 + (0.75 - 1) ** 2) / 2

        assert expected_bce_loss + expected_score_loss == pytest.approx(loss.item(), abs=1e-5)

    def test_get_instance_masks_no_valid_instances(self, device: str, model_config: Dict[str, Any]):
        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            **model_config,
        ).to(device)

        instance_ids = torch.tensor([-1, -1, -1], dtype=torch.long, device=device)

        instance_masks, unique_instance_ids = head.get_instance_masks(instance_ids)

        assert instance_masks.shape == torch.Size([0, 3])
        assert len(unique_instance_ids) == 0

    def test_get_instance_masks_excludes_unlabeled_instance_ids(self, device: str, model_config: Dict[str, Any]):
        invalid_instance_id = -1
        unlabeled_instance_id = -2
        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
            **model_config,
        ).to(device)

        instance_ids = torch.tensor(
            [0, unlabeled_instance_id, 1, invalid_instance_id, 0], dtype=torch.long, device=device
        )

        instance_masks, unique_instance_ids = head.get_instance_masks(instance_ids)

        expected_instance_masks = np.array(
            [
                [True, False, False, False, True],
                [False, False, True, False, False],
            ],
            dtype=bool,
        )

        np.testing.assert_array_equal(np.array([0, 1]), unique_instance_ids.cpu().numpy())
        np.testing.assert_array_equal(expected_instance_masks, instance_masks.cpu().numpy())

    @pytest.mark.parametrize("pass_instance_embeddings, pass_semantic_labels", ((True, False), (False, True)))
    def test_missing_inputs_for_forest_former_3d_query_initialization(
        self,
        pass_instance_embeddings: bool,
        pass_semantic_labels: bool,
        device: str,
        coarse_class_to_id: Dict[str, Dict[str, int]],
        model_config: Dict[str, Any],
    ):
        head = OneFormer3DHead(
            query_initializers=[
                ForestFormer3DQueryInitializerConfig(
                    num_instance_queries=5, target_classes=["tree"], semantic_masking_head="coarse"
                )
            ],
            coarse_class_to_id=coarse_class_to_id,
            **model_config,
        ).to(device)

        num_points = 10
        input_points = torch.randn((num_points, 3), dtype=torch.float, device=device)
        backbone_features = torch.randn((num_points, 32), dtype=torch.float, device=device)
        batch_indices = torch.zeros(num_points, dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([num_points], dtype=torch.long, device=device)

        if pass_instance_embeddings:
            instance_embeddings = torch.randn((num_points, 5), dtype=torch.float, device=device)
        else:
            instance_embeddings = None
        if pass_semantic_labels:
            semantic_labels = {"coarse": torch.randint(0, 2, (num_points,), dtype=torch.long, device=device)}
        else:
            semantic_labels = None

        with pytest.raises(ValueError):
            head(
                input_points,
                backbone_features,
                batch_indices,
                point_cloud_sizes,
                instance_embeddings=instance_embeddings,
                semantic_labels=semantic_labels,
            )

    @pytest.mark.parametrize(
        "query_initializer",
        (
            CrownTopQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse"),
            TreeisoNetQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse"),
            TreeXQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse"),
        ),
    )
    def test_missing_semantic_labels_for_treeiso_net_query_initialization(
        self,
        device: str,
        query_initializer: OneFormer3DQueryInitializerConfig,
        coarse_class_to_id: Dict[str, Dict[str, int]],
        model_config: Dict[str, Any],
    ):
        head = OneFormer3DHead(
            query_initializers=[query_initializer],
            coarse_class_to_id=coarse_class_to_id,
            **model_config,
        ).to(device)

        num_points = 10
        input_points = torch.randn((num_points, 3), dtype=torch.float, device=device)
        backbone_features = torch.randn((num_points, 32), dtype=torch.float, device=device)
        batch_indices = torch.zeros(num_points, dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([num_points], dtype=torch.long, device=device)

        with pytest.raises(ValueError):
            head(
                input_points,
                backbone_features,
                batch_indices,
                point_cloud_sizes,
                semantic_labels=None,
            )

    @pytest.mark.parametrize("class_distribution", (None, np.array([1, 2, 3])))
    def test_invalid_class_distribution(self, class_distribution: np.array, device: str, model_config):
        model_config["class_to_id"] = {"terrain": 0, "tree": 1}
        model_config["semantic_loss_class_weight"] = "linear"
        with pytest.raises(ValueError):
            OneFormer3DHead(
                query_initializers=[ForestFormer3DQueryInitializerConfig(num_instance_queries=5)],
                class_distribution=class_distribution,
                **model_config,
            ).to(device)

    def test_missing_class_distribution_for_heterogenous_labels(self, device: str, model_config):
        model_config["semantic_loss_class_weight"] = "linear"

        class_aggregation_per_labeling_type = {
            "detailed": {"terrain": ["terrain"], "stem": ["stem"], "crown": ["crown"]},
            "binary": {"terrain": ["terrain"], "tree": ["stem", "crown"]},
        }
        class_to_id_per_labeling_type = {
            "detailed": model_config["class_to_id"],
            "binary": {"terrain": 0, "tree": 1},
        }

        with pytest.raises(ValueError):
            OneFormer3DHead(
                query_initializers=[ForestFormer3DQueryInitializerConfig(num_instance_queries=5)],
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                unlabeled_class_id=-1,
                **model_config,
            ).to(device)

    @pytest.mark.parametrize("allow_partial_labels", (True, False))
    def test_remap_target(self, allow_partial_labels: bool, device: str, model_config):
        class_aggregation_per_labeling_type = {
            "detailed": {"terrain": ["terrain"], "stem": ["stem"], "crown": ["crown"]},
            "binary": {"terrain": ["terrain"], "tree": ["stem", "crown"]},
        }
        class_to_id_per_labeling_type = {
            "detailed": model_config["class_to_id"],
            "binary": {"terrain": 0, "tree": 1},
        }

        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            allow_partial_labels=allow_partial_labels,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            unlabeled_class_id=-1,
            **model_config,
        ).to(device)

        target = torch.tensor([0, 1, 2, 0, 1, 0], dtype=torch.long, device=device)
        batch_indices = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long, device=device)
        labeling_types = ["detailed", "binary", "binary"]

        remapped_target = head.remap_target(target, batch_indices, labeling_types=labeling_types)

        if allow_partial_labels:
            expected_remapped_target = np.array([0, 1, 2, 0, -1, 0], dtype=np.int64)
        else:
            expected_remapped_target = np.array([0, 1, 2, -1, -1, -1], dtype=np.int64)

        np.testing.assert_array_equal(remapped_target.cpu().numpy(), expected_remapped_target)

    def test_invalid_matcher(self, device, model_config):
        model_config["matcher_config"] = HungarianMatcherConfig()
        model_config["matcher_config"].type = "invalid"

        with pytest.raises(ValueError):
            OneFormer3DHead(
                query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
                **model_config,
            ).to(device)

    def test_invalid_query_initializer_matcher_combination(self, device, model_config):
        model_config["matcher_config"] = One2ManyMatcherConfig()

        with pytest.raises(ValueError):
            OneFormer3DHead(
                query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
                **model_config,
            ).to(device)

    @pytest.mark.parametrize(
        "query_initializer_config",
        (
            CrownTopQueryInitializerConfig(
                target_classes=["tree"],
                semantic_masking_head="coarse",
            ),
            ForestFormer3DQueryInitializerConfig(
                num_instance_queries=5,
                target_classes=["tree"],
                semantic_masking_head="coarse",
            ),
            TreeisoNetQueryInitializerConfig(
                target_classes=["tree"],
                semantic_masking_head="coarse",
            ),
            TreeXQueryInitializerConfig(
                target_classes=["tree"],
                semantic_masking_head="coarse",
            ),
        ),
    )
    def test_missing_coarse_class_to_id(self, query_initializer_config, device: str, model_config):
        with pytest.raises(ValueError):
            OneFormer3DHead(
                query_initializers=[query_initializer_config],
                **model_config,
            ).to(device)

    def test_no_query_initializers_configured(self, device: str, model_config):
        with pytest.raises(ValueError):
            OneFormer3DHead(query_initializers=[], **model_config).to(device)

    def test_class_distribution_per_labeling_type_without_heterogenous_labels(self, device: str, model_config):
        model_config["semantic_loss_class_weight"] = "linear"

        with pytest.raises(ValueError):
            OneFormer3DHead(
                query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
                class_distribution_per_labeling_type={"detailed": np.array([1, 2, 3], dtype=np.int64)},
                **model_config,
            ).to(device)

    def test_loss_weighting_with_heterogenous_labels(  # pylint: disable=too-many-locals
        self, device: str, model_config
    ):
        model_config["semantic_loss_class_weight"] = "linear"
        model_config["instance_bce_loss_weight"] = 0
        model_config["instance_dice_loss_weight"] = 0
        model_config["instance_score_loss_weight"] = 0

        class_aggregation_per_labeling_type = {
            "detailed": {"terrain": ["terrain"], "stem": ["stem"], "crown": ["crown"]},
            "binary": {"terrain": ["terrain"], "tree": ["stem", "crown"]},
        }
        class_to_id_per_labeling_type = {
            "detailed": model_config["class_to_id"],
            "binary": {"terrain": 0, "tree": 1},
        }
        class_distribution_per_labeling_type = {
            "detailed": np.array([1, 1, 1], dtype=np.int64),
            "binary": np.array([2, 3], dtype=np.int64),
        }

        head = OneFormer3DHead(
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            unlabeled_class_id=-1,
            **model_config,
        ).to(device)

        semantic_class_probs = torch.tensor(
            [[0.9, 0.1, 0.1], [0.05, 0.8, 0.1], [0.05, 0.1, 0.8]], dtype=torch.float, device=device
        )
        mask_logits = [semantic_class_probs.log().T]
        scores = [torch.ones((len(model_config["class_to_id"]), 1), dtype=torch.float, device=device)]

        oneformer_3d_output = {
            "decoder_output": {
                "mask_logits": mask_logits,
                "scores": scores,
            },
            "voxel_query_indices": None,
            "voxel_to_point": torch.arange(len(semantic_class_probs), dtype=torch.long, device=device),
            "point_to_voxel": torch.arange(len(semantic_class_probs), dtype=torch.long, device=device),
        }
        target_semantic_classes = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
        target_instance_ids = torch.full_like(target_semantic_classes, fill_value=-1)
        batch_indices = torch.zeros(len(target_semantic_classes), dtype=torch.long, device=device)

        loss = head.compute_loss(
            oneformer_3d_output,
            target_semantic_classes,
            target_instance_ids,
            [{}],
            batch_indices,
        )

        # The binary labeling type contributes only its terrain count when remapped to the detailed label space;
        # its aggregated tree class is not compatible with either detailed stem or crown.
        aggregated_class_distribution = np.array([3, 1, 1], dtype=np.int64)
        expected_class_weights = loss_class_weights(
            "linear", aggregated_class_distribution, sampling_weight="unweighted"
        ).to(device)
        expected_loss = (
            expected_class_weights[target_semantic_classes]
            * torch.nn.functional.cross_entropy(semantic_class_probs.log(), target_semantic_classes, reduction="none")
        ).mean()

        assert expected_loss.item() == pytest.approx(loss.item(), abs=1e-4)

    @pytest.mark.parametrize(
        "pass_class_aggregation_per_labeling_type, pass_class_to_id_per_labeling_type",
        ((True, False), (False, True)),
    )
    def test_invalid_heterogenous_label_parameters(
        self,
        pass_class_aggregation_per_labeling_type: bool,
        pass_class_to_id_per_labeling_type: bool,
        device: str,
        model_config,
    ):
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]]
        if pass_class_aggregation_per_labeling_type:
            class_aggregation_per_labeling_type = {
                "detailed": {"terrain": ["terrain"], "stem": ["stem"], "crown": ["crown"]},
                "binary": {"terrain": ["terrain"], "tree": ["stem", "crown"]},
            }
        else:
            class_aggregation_per_labeling_type = None

        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]]
        if pass_class_to_id_per_labeling_type:
            class_to_id_per_labeling_type = {
                "detailed": model_config["class_to_id"],
                "binary": {"terrain": 0, "tree": 1},
            }
        else:
            class_to_id_per_labeling_type = None

        with pytest.raises(ValueError):
            OneFormer3DHead(
                query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=5)],
                class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
                class_to_id_per_labeling_type=class_to_id_per_labeling_type,
                **model_config,
            ).to(device)
