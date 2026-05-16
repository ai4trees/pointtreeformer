"""Instance segmentation head that predicts embedding vectors."""

__all__ = ["InstanceEmbeddingHead"]

from functools import partial
from typing import cast, Dict, List, Optional

from sklearn.cluster import MeanShift
import torch

from pointtorch_dev.losses.instance_segmentation import DiscriminativeLoss
from pointtorch_dev.models.blocks import PointMLP


class InstanceEmbeddingHead(PointMLP):
    """
    Instance segmentation head that predicts embedding vectors that are similar for points belonging to the same
    instance and different for points belonging to different instances. This approach was proposed in `Wang, Xinlong, \
    et al. "Associatively Segmenting Instances and Semantics in Point Clouds." Proceedings of the IEEE/CVF Conference \
    on Computer Vision and Pattern Recognition. 2019. <https://doi.org/10.1109/CVPR.2019.00422>`__. A variation of this
    approach is used in `Xiang, Binbin, et al. "Automated Forest Inventory: Analysis of High-Density Airborne LiDAR \
    Point Clouds With 3D Deep Learning." Remote Sensing of Environment 305 (2024): 114078. \
    <https://doi.org/10.1016/j.rse.2024.114078>.`__ To generate instance proposals, the embedding vectors are clustered
    using the mean-shift algorithm.

    Args:
        input_channels: Number of feature channels that the head receives as input.
        cluster_bandwidth: Bandwith to be used for the mean-shift clustering of the embedding vectors to generate the
            instance proposals.
        embedding_dim: Number of dimensions that the predicted embedding vectors should have. Defaults to 5.
        hidden_layers: Number of hidden layers that the head should have. Defaults to 1.
        ignore_class_ids: Semantic class IDs of classes to be ignored during instance segmentation.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        unlabeled_instance_id: A target value that is ignored in the instance segmentation loss and metric computation.
            Defaults to :code:`None`.
        loss_weight: Relative weight that the loss of the classification head should receive compared to other heads
            when training multi-head models. Defaults to 1.
        loss_delta_var: Cutoff to be used for the intra-cluster variance loss. Defaults to 0.5.
        loss_delta_dist: Cutoff to be used for the inter-cluster distance loss. Defaults to 1.5.
        loss_regularization_weight: Weight of the regularization term in the loss computation. Defaults to 0.001.
        min_cluster_size: Minimum number of points that each instance proposal should have. Defaults to 50. Instance
            proposals with less points are discarded and assigned :code:`invalid_instance_id`.
    """

    def __init__(
        self,
        input_channels: int,
        *,
        class_to_id: Optional[Dict[str, int]] = None,
        cluster_bandwidth: float = 0.6,
        embedding_dim: int = 5,
        hidden_layers: int = 1,
        ignore_classes: Optional[List[str]] = None,
        invalid_instance_id: int = -1,
        unlabeled_instance_id: Optional[int] = None,
        loss_weight: float = 1.0,
        loss_delta_var: float = 0.5,
        loss_delta_dist: float = 1.5,
        loss_regularization_weight: float = 0.001,
        min_cluster_size: int = 50,
    ):

        super().__init__(
            [input_channels, *[input_channels] * hidden_layers, embedding_dim],
            norm_fn=partial(torch.nn.LayerNorm, eps=1e-4),  # type: ignore[arg-type]
            last_layer_with_activation=False,
            last_layer_bias=True,
        )

        self._mean_shift = MeanShift(bandwidth=cluster_bandwidth, bin_seeding=True, cluster_all=False, n_jobs=-1)
        self._min_cluster_size = min_cluster_size

        if ignore_classes is not None:
            if class_to_id is None:
                raise ValueError("'class_to_id' must be set when 'ignore_class_ids' is not None.")
            ignore_class_ids = [class_to_id[class_name] for class_name in ignore_classes]
            self.register_buffer("ignore_class_ids", torch.tensor(ignore_class_ids, dtype=torch.long))
        else:
            self.register_buffer("ignore_class_ids", torch.empty((0,), dtype=torch.long))
        self._invalid_instance_id = invalid_instance_id
        self._unlabeled_instance_id = unlabeled_instance_id

        self._loss = DiscriminativeLoss(
            delta_var=loss_delta_var, delta_dist=loss_delta_dist, weight_reg=loss_regularization_weight
        )
        self._loss_weight = loss_weight

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor, batch_indices: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the combined loss consisting of a term maximising the intra-instance similarity of the embedding
        vectors, a term maximising the inter-instance difference of the embedding vectors, and a regularization term.

        Args:
            prediction: The prediction tensor, i.e., the predicted embedding vectors for each point.
            target: The target tensor, i.e., the target instance IDs for each point.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.

        Returns:
            Loss value.

        Shape:
            - | :attr:`prediction`: :math:`(N, D)`
            - | :attr:`target`: :math:`(N)`
            - | :attr:`batch_indices`: :math:`(N)`
            - | Output: Scalar.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`D = \text{ number of embedding dimensions}`
        """

        mask = target != self._invalid_instance_id
        if self._unlabeled_instance_id is not None:
            mask = torch.logical_and(
                mask,
                target != self._unlabeled_instance_id,
            )

        return self._loss_weight * self._loss(prediction, target, batch_indices, mask=mask)

    def get_instance_proposals(  # pylint: disable=too-many-locals
        self,
        embeddings: torch.Tensor,
        batch_indices: torch.Tensor,
        semantic_segmentation_labels: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        r"""
        Generates instance proposals by clustering the predicted embedding vectors using the mean-shift algorithm.

        Args:
            embeddings: Embedding vectors predicted for each point.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            semantic_segmentation_labels: Semantic segmentation labels predicted for each point. Defaults to
                :code:`None`.

        Returns:
            List of instance proposals where each proposal is represented by the indices of the points belonging to the
            respective instance.

        Shape:
            - | :attr:`embeddings`: :math:`(N, D)`
            - | :attr:`semantic_segmentation_labels`: :math:`(N)`
            - | Output: The list of tensors has shape `(N_1, ..., N_I)`.
              |
              | where
              |
              | :math:`N = \text{ number of points}`
              | :math:`D = \text{ number of embedding dimensions}`
              | :math:`I = \text{ number of instances}`
              | :math:`N_i = \text{ number of points belonging to the i-th instance}`
        """

        device = embeddings.device
        indices = torch.arange(len(embeddings), device=device, dtype=torch.long)
        if semantic_segmentation_labels is not None:
            unique_semantic_segmentation_labels = torch.unique(semantic_segmentation_labels)
            unique_semantic_segmentation_labels = unique_semantic_segmentation_labels[
                torch.isin(unique_semantic_segmentation_labels, cast(torch.Tensor, self.ignore_class_ids), invert=True)
            ]
        else:
            unique_semantic_segmentation_labels = [None]

        clusters = []
        cluster_sizes = []
        for batch_idx in torch.unique(batch_indices):
            mask_batch_indices = batch_indices == batch_idx
            for label in unique_semantic_segmentation_labels:
                if label is not None:
                    mask = torch.logical_and(mask_batch_indices, semantic_segmentation_labels == label)
                else:
                    mask = mask_batch_indices
                if mask.sum() == 0:
                    continue
                cluster_labels_np = self._mean_shift.fit(embeddings[mask].detach().cpu().numpy()).labels_
                cluster_labels = torch.from_numpy(cluster_labels_np).to(device)

                for cluster_label in torch.unique(cluster_labels):
                    if cluster_label == -1:
                        continue
                    cluster_indices = indices[mask][cluster_labels == cluster_label]
                    if len(cluster_indices) >= self._min_cluster_size:
                        clusters.append(cluster_indices)
                        cluster_sizes.append(len(cluster_indices))

        return clusters
