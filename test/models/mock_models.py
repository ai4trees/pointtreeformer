"""Mocked model components."""

__all__ = ["MockBackboneModel", "MockClassificationHead", "MockInstanceEmbeddingHead", "MockScoreNet"]

from typing import Dict, List, Optional

import torch
from torch.nn.functional import one_hot


class MockBackboneModel(torch.nn.Module):
    """
    Mocked backbone model that just passes trough the input features.

    Args:
        input_channels: Number of input feature channels.
        output_channels: Number of output feature channels.
        pass_through: Whether the model should return the inputs as outputs without any modification.
    """

    def __init__(self, input_channels: int, output_channels: int, pass_through: bool = False):
        super().__init__()
        self._pass_through = pass_through
        self.mock_layer = torch.nn.Linear(input_channels, output_channels)

    def forward(self, x: torch.Tensor, *args):  # pylint: disable=unused-argument
        if self._pass_through:
            return x
        return self.mock_layer(x)


class MockClassificationHead(torch.nn.Module):
    """
    Mocked classification head that returns the ground-truth labels as prediction.

    Args:
        mocked_head: Head to be mocked.
        num_classes: Number of semantic classes.
        classification_channel: Index of the input feature channel containing the ground-truth classification labels.
        classes_to_aggregate: Mapping of aggregated, coarse class IDs to original class IDs. Defaults to :code:`None`.
    """

    def __init__(
        self,
        mocked_head: torch.nn.Module,
        num_classes: int,
        classification_channel: int,
        classes_to_aggregate: Optional[Dict[int, List[int]]] = None,
    ):
        super().__init__()
        self.mock_layer = torch.nn.Linear(1, 2)
        self._num_classes = num_classes
        self._classification_channel = classification_channel
        self._classes_to_aggregate = classes_to_aggregate
        self._num_coarse_classes = len(classes_to_aggregate) if classes_to_aggregate is not None else num_classes
        self._mocked_head = mocked_head

        self.register_buffer("class_remapping", torch.full((self._num_classes,), dtype=torch.long, fill_value=-1))
        if self._classes_to_aggregate is not None:
            for coarse_class_idx in range(self._num_coarse_classes):
                for fine_class_idx in self._classes_to_aggregate[coarse_class_idx]:
                    self.class_remapping[fine_class_idx] = coarse_class_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._classes_to_aggregate is not None:
            class_probabilities = torch.zeros((len(x), self._num_coarse_classes), device=x.device, dtype=x.dtype)

            for fine_class_idx, coarse_class_idx in enumerate(self.class_remapping):
                class_probabilities[:, self.class_remapping[coarse_class_idx]] += x[:, fine_class_idx]
            return class_probabilities
        class_labels = x[:, self._classification_channel].to(torch.long)

        return one_hot(class_labels, num_classes=self._num_classes).to(x.dtype)  # pylint: disable=not-callable

    def compute_loss(self, prediction: torch.Tensor, *args) -> torch.Tensor:  # pylint: disable=unused-argument

        return torch.tensor(0, dtype=torch.float, device=prediction.device, requires_grad=True)

    def remap_target(
        self, target: torch.Tensor, batch_indices: torch.Tensor, labeling_types: Optional[List[str]] = None
    ) -> torch.Tensor:
        if hasattr(self._mocked_head, "remap_target"):
            return self._mocked_head.remap_target(target, batch_indices, labeling_types)  # type: ignore[attr-defined]

        return target

    def id_to_class(self) -> Dict[int, str]:
        id_to_class_mapping = {}

        for class_idx in range(self._num_coarse_classes):
            id_to_class_mapping[class_idx] = f"class_{class_idx}"

        return id_to_class_mapping


class MockInstanceEmbeddingHead(torch.nn.Module):
    """
    Mocked instance embedding head that uses the ground-truth labels to return embeddings that perfectly delineate
    instances.

    Args:
        instance_label_channel: Index of the input feature channel containing the ground-truth instance labels.
        semantic_classes: IDs of the semantic classes for which instances should be predicted.
        embedding_dim: Number of dimensions that the predicted embedding vectors should have. Defaults to 5.
    """

    def __init__(
        self,
        instance_label_channel: int,
        semantic_classes: List[int],
        embedding_dim: int = 5,
    ):
        super().__init__()
        self.mock_layer = torch.nn.Linear(1, 2)
        self._instance_label_channel = instance_label_channel
        self.embedding_dim = embedding_dim
        self._semantic_classes = semantic_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        instance_embeddings = torch.zeros((len(x), self.embedding_dim), device=x.device, dtype=x.dtype)

        target_instance_ids = x[:, self._instance_label_channel].to(torch.long)

        offset = 10

        for instance_id in torch.unique(target_instance_ids):
            if instance_id == -1:
                continue
            instance_embeddings[target_instance_ids == instance_id] = offset * (1 + instance_id).to(x.dtype)

        return instance_embeddings

    def compute_loss(self, prediction: torch.Tensor, *args) -> torch.Tensor:  # pylint: disable=unused-argument

        return torch.tensor(0, dtype=torch.float, device=prediction.device, requires_grad=True)

    def get_instance_proposals(
        self,
        embeddings: torch.Tensor,
        batch_indices: torch.Tensor,
        semantic_segmentation_labels: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        instance_proposals = []

        point_indices = torch.arange(len(embeddings), device=embeddings.device, dtype=torch.long)

        unique_embeddings = torch.unique(torch.column_stack((batch_indices.to(embeddings.dtype), embeddings)), dim=0)

        for unique_embedding in unique_embeddings:
            mask = torch.logical_and(
                batch_indices == unique_embedding[0], (embeddings == unique_embedding[1:]).all(dim=-1)
            )
            mask = torch.logical_and(
                mask,
                torch.isin(
                    semantic_segmentation_labels,
                    torch.tensor(
                        self._semantic_classes,
                        device=semantic_segmentation_labels.device,
                        dtype=semantic_segmentation_labels.dtype,
                    ),
                ),
            )
            instance_proposals.append(point_indices[mask])

        return instance_proposals


class MockScoreNet(torch.nn.Module):
    """
    Mocked ScoreNet head that returns a score of one for each ground-truth instance.

    Args:
        instance_label_channel: Index of the input feature channel containing the ground-truth instance labels.
    """

    def __init__(
        self,
        instance_label_channel: int,
    ):
        super().__init__()
        self.mock_layer = torch.nn.Linear(1, 2)
        self._instance_label_channel = instance_label_channel

    def forward(self, instance_features: torch.Tensor, _: torch.Tensor, instance_sizes: torch.Tensor) -> torch.Tensor:

        return torch.ones(len(instance_sizes), device=instance_sizes.device, dtype=instance_features.dtype)

    def compute_loss(self, prediction: torch.Tensor, _: torch.Tensor) -> torch.Tensor:

        return torch.tensor(0, dtype=torch.float, device=prediction.device, requires_grad=True)
