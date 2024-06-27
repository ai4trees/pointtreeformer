""" Non-maximum suppression. """

__all__ = ["non_max_suppression"]

import numpy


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
