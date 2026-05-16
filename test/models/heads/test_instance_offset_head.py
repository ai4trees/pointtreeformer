"""Tests for pointtorch_dev.models.heads.InstanceOffsetHead."""

import pytest
import torch

from pointtorch_dev.models.heads import InstanceOffsetHead


class TestInstanceOffsetHead:
    """Tests for pointtorch_dev.models.heads.InstanceOffsetHead."""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, device: str):
        num_points = 50
        input_channels = 32
        offset_dim = 3
        class_to_id = {"terrain": 0, "low vegetation": 1, "tree trunk": 2, "tree crown": 3}

        instance_offset_head = InstanceOffsetHead(input_channels, class_to_id=class_to_id, offset_dim=offset_dim).to(
            device
        )

        input_features = torch.randn((num_points, input_channels), dtype=torch.float, device=device)
        offset_target = torch.randn((num_points, offset_dim), dtype=torch.float, device=device)
        target = torch.tensor([0] * 10 + [-1] * 10 + [1] * 30)

        prediction = instance_offset_head(input_features)

        loss = instance_offset_head.compute_loss(prediction, offset_target, target)

        assert (num_points, offset_dim) == prediction.shape
        assert loss.numel() == 1

    @pytest.mark.parametrize("use_semantic_labels, ignore_class", [(True, True), (True, False), (False, False)])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_get_instance_proposals(self, use_semantic_labels: bool, ignore_class: bool, device: str):
        input_channels = 32
        coords = torch.tensor(
            [[1, 0, 0], [2, 1, 0], [1, 1, 0], [2, 2, 0], [1, 2, 0], [1, 1, 1], [5, 5, 5], [0, 1, 0], [1, 0, 0]],
            device=device,
            dtype=torch.float,
        )
        offsets = torch.tensor(
            [
                [-0.9, 0, 0],  # batch item 0
                [0, 1, 0],
                [-0.9, -0.9, 0],
                [0, 0, 0],
                [1, 0.1, 0],
                [1, 1, -1],
                [0, 0, 0],
                [0.5, -0.5, 0],
                [-0.5, 0.5, 0],
            ],
            device=device,
            dtype=torch.float,
        )

        batch_indices = torch.tensor([0] * 7 + [1] * 2, dtype=torch.long, device=device)
        semantic_segmentation_labels = torch.tensor([2, 2, 2, 1, 1, 2, 2, 2, 2], dtype=torch.long, device=device)

        ignore_classes = None
        if use_semantic_labels:
            class_to_id = {
                "terrain": 0,
                "low vegetation": 1,
                "tree": 2,
            }
            if ignore_class:
                ignore_classes = ["terrain", "low vegetation"]
                expected_instance_proposals = [[0, 2], [1, 5], [7, 8]]
            else:
                expected_instance_proposals = [[0, 2], [1, 5], [3, 4], [7, 8]]
        else:
            class_to_id = None
            semantic_segmentation_labels = None
            expected_instance_proposals = [[0, 2], [1, 3, 4, 5], [7, 8]]

        instance_offset_head = InstanceOffsetHead(
            input_channels,
            class_to_id=class_to_id,
            offset_dim=offsets.shape[1],
            ignore_classes=ignore_classes,
            min_cluster_size=2,
        ).to(device)

        instance_proposals = instance_offset_head.get_instance_proposals(
            coords,
            offsets,
            batch_indices,
            semantic_segmentation_labels=semantic_segmentation_labels,
        )

        assert len(instance_proposals) == len(expected_instance_proposals)

        for instance_proposal in instance_proposals:
            assert sorted(instance_proposal.cpu().tolist()) in expected_instance_proposals

    def test_invalid_class_to_id(self):
        with pytest.raises(ValueError):
            InstanceOffsetHead(input_channels=32, class_to_id=None, ignore_classes=["test"])

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_compute_loss(self, device: str):
        invalid_instance_id = -1
        unlabeled_instance_id = -2
        instance_offset_head = InstanceOffsetHead(
            input_channels=32,
            class_to_id=None,
            offset_dim=3,
            invalid_instance_id=invalid_instance_id,
            unlabeled_instance_id=unlabeled_instance_id,
        ).to(device)

        prediction = torch.tensor(
            [[-1, 0, 0], [1, 2, 3], [1, 1, 1], [1, 0, 0], [1, 2, 3]], device=device, dtype=torch.float
        )
        offset_target = torch.tensor(
            [[-1, 0, 0], [-1, -1, -1], [1, 1, 1], [1, 0, 0], [-1, -1, -1]], device=device, dtype=torch.float
        )
        target = torch.tensor([0, invalid_instance_id, 0, 1, unlabeled_instance_id], device=device, dtype=torch.long)

        loss = instance_offset_head.compute_loss(prediction, offset_target, target)

        expected_loss = -1

        assert expected_loss == loss.item()
