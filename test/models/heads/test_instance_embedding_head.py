"""Tests for pointtorch_dev.models.heads.InstanceEmbeddingHead."""

import pytest
import torch

from pointtorch_dev.models.heads import InstanceEmbeddingHead


class TestInstanceEmbeddingHead:
    """Tests for pointtorch_dev.models.heads.InstanceEmbeddingHead."""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, device: str):
        num_points = 50
        input_channels = 32
        embedding_dim = 4
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        instance_embedding_head = InstanceEmbeddingHead(
            input_channels, class_to_id=class_to_id, embedding_dim=embedding_dim
        ).to(device)

        input_features = torch.randn((num_points, input_channels), dtype=torch.float, device=device)
        target = torch.tensor([1] * 10 + [-1] * 20 + [0] * 20, dtype=torch.long, device=device)
        batch_indices = torch.tensor([0] * 40 + [1] * 10, dtype=torch.long, device=device)

        prediction = instance_embedding_head(input_features)

        loss = instance_embedding_head.compute_loss(prediction, target, batch_indices)

        assert (num_points, embedding_dim) == prediction.shape
        assert loss.numel() == 1

    @pytest.mark.parametrize("use_semantic_labels, ignore_class_id", [(True, True), (True, False), (False, False)])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_get_instance_proposals(self, use_semantic_labels: bool, ignore_class_id: bool, device: str):
        input_channels = 32
        embeddings = torch.tensor(
            [
                [0, 0, 0, 0],  # batch item 0
                [0, 5, 5, 1],
                [0.1, 0, -0.1, 0.2],
                [0, 0, 0.1, 0.2],
                [0.1, 0, -0.1, 0.2],
                [0, 5, 5.1, 1.1],
                [0, 5, 5.1, 1.1],
                [0.1, 4.9, 5, 1],  # batch item 1
                [1, 1, 1, 1],
                [0, 5.1, 5, 1.1],
                [0, 5.1, 5, 1.1],
                [0, 100, 0, 0],
            ],
            device=device,
            dtype=torch.float,
        )

        batch_indices = torch.tensor([0] * 7 + [1] * 5, dtype=torch.long, device=device)
        semantic_segmentation_labels = torch.tensor(
            [2, 2, 0, 0, 2, 2, 2, 2, 2, 2, 1, 2], dtype=torch.long, device=device
        )

        ignore_classes = None
        if use_semantic_labels:
            class_to_id = {
                "terrain": 0,
                "low vegetation": 1,
                "tree": 2,
            }
            if ignore_class_id:
                ignore_classes = ["terrain", "low vegetation"]
                expected_instance_proposals = [[0, 4], [1, 5, 6], [7, 9]]
            else:
                expected_instance_proposals = [[0, 4], [2, 3], [1, 5, 6], [7, 9]]
        else:
            semantic_segmentation_labels = None
            class_to_id = None
            expected_instance_proposals = [[0, 2, 3, 4], [1, 5, 6], [7, 9, 10]]

        instance_embedding_head = InstanceEmbeddingHead(
            input_channels,
            class_to_id=class_to_id,
            embedding_dim=embeddings.shape[1],
            ignore_classes=ignore_classes,
            min_cluster_size=2,
        ).to(device)

        instance_proposals = instance_embedding_head.get_instance_proposals(
            embeddings,
            batch_indices,
            semantic_segmentation_labels=semantic_segmentation_labels,
        )

        assert len(instance_proposals) == len(expected_instance_proposals)

        for instance_proposal in instance_proposals:
            assert sorted(instance_proposal.cpu().tolist()) in expected_instance_proposals

    def test_invalid_class_to_id(self):
        with pytest.raises(ValueError):
            InstanceEmbeddingHead(input_channels=32, class_to_id=None, ignore_classes=["test"])

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_compute_loss(self, device: str):
        loss_regularization_weight = 0.1
        invalid_instance_id = -1
        unlabeled_instance_id = -2

        instance_embedding_head = InstanceEmbeddingHead(
            input_channels=32,
            class_to_id=None,
            embedding_dim=4,
            ignore_classes=None,
            min_cluster_size=2,
            loss_regularization_weight=loss_regularization_weight,
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
        ).to(device)

        prediction = torch.tensor(
            [[0, 0, 0, 0], [5, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], device=device, dtype=torch.float
        )
        target = torch.tensor([1, 0, invalid_instance_id, unlabeled_instance_id, 2], device=device, dtype=torch.long)
        batch_indices = torch.tensor([0, 0, 0, 0, 1], device=device, dtype=torch.long)

        loss = instance_embedding_head.compute_loss(prediction, target, batch_indices)

        expected_loss = torch.tensor([2.5, 0], dtype=torch.float).mean() * loss_regularization_weight

        assert expected_loss.item() == loss.item()
