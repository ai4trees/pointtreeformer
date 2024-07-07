""" Non-maximum suppression. """

__all__ = ["non_max_suppression", "compute_pairwise_ious"]

import numpy


def compute_pairwise_ious(instances: numpy.ndarray, instance_sizes: numpy.ndarray, eps: float = 1e-8) -> numpy.ndarray:
    r"""
    Computes pairwise intersection over union (IoU) between instances.

    Args:
        instances: List of instances where each instance is represented by a set of point indices.
        instance_sizes: Number of points belonging to each instance.

    Returns:
        Pairwise IoU scores.

    Shape:
        - :attr:`instances`: :math:`(N_1 + ... + N_I)`
        - :attr:`instance_sizes`: :math:`(I)`
        - Output: :math:`(I, I)`

          | where
          |
          | :math:`I = \text{ number of instances}`
          | :math:`N_i = \text{ number of points belonging to the i-th instance}`
    """

    if len(instance_sizes) == 0:
        return numpy.empty((0, 0), dtype=numpy.float32)

    split_instances = numpy.split(instances, instance_sizes[:-1])

    ious = numpy.zeros((len(instance_sizes), len(instance_sizes)), dtype=numpy.float64)

    for idx_1, instance_proposal in enumerate(split_instances):
        for idx_2, second_instance_proposal in enumerate(split_instances):
            intersection = len(numpy.intersect1d(instance_proposal, second_instance_proposal))
            union = len(instance_proposal) + len(second_instance_proposal) - intersection
            ious[idx_1, idx_2] = intersection / (union + eps)

    return ious


def non_max_suppression(ious: numpy.ndarray, scores: numpy.ndarray, iou_threshold: float) -> numpy.ndarray:
    r"""
    Non-maximum suppression operation for instance detection.

    Args:
        ious: Pairwise intersection over union of all instance proposals.
        scores: Confidence scores for each instance proposal.
        iou_threshold: Maximum IoU that two instances can have in order to be kept as separate instances.

    Returns:
        Indices of the instances remaining after non-maximum suppression.

    Shape:
        - :attr:`ious`: :math:`(I, I)`
        - :attr:`scores`: :math:`(I)`
        - Output: :math:`(I')`

          | where
          |
          | :math:`I = \text{ number of instance proposals}`
          | :math:`I' = \text{ number of instances remaining after non-maximum suppression}'`
    """

    # sort confidence scores in descending order
    sorted_indices = scores.argsort()[::-1]
    picked_instance_indices = []

    while len(sorted_indices) > 0:
        i = sorted_indices[0]
        picked_instance_indices.append(i)
        iou = ious[i, sorted_indices[1:]]
        remove_indices = numpy.where(iou > iou_threshold)[0]
        sorted_indices = numpy.delete(sorted_indices, 0)
        sorted_indices = numpy.delete(sorted_indices, remove_indices)

    return numpy.array(picked_instance_indices, dtype=numpy.int64)
