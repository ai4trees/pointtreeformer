"""Matching of ground truth and predicted instances."""

from typing import Dict, Tuple

import torch


def match_instances(  # pylint: disable=too-many-locals
    prediction: torch.Tensor, target: torch.Tensor, invalid_instance_id: int = -1, iou_treshold: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    r"""
    Matches instances from the ground truth and the prediction based on their intersection over union (IoU).

    Args:
        prediction: Predicted instance ID for each point.
        target: Ground truth instance ID for each point.
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance. Defaults to -1.
        iou_treshold: Minimum IoU score that a ground truth and a predicted instance must exceed in order to be
            matched. The value must be greater than 0.5 in order to achieve a unique matching. Defaults to 0.5.

    Returns:
        Tuple of two tensors and a dictionary of tensors. The first tensor contains the ID of the matching target
        instance for each predicted instance. Predicted instances that are not matched to a target instance are assigned
        :code:`invalid_tree_id`. The second tensor contains the ID of the matching predicted instance for each target
        instance. Target instances that are not matched to a predicted instance are assigned :code:`invalid_tree_id`.
        The dictionary contains the keys `"iou"`, `"precision"`, `"recall"`. The values are tensors whose length is
        equal to the number of predicted instances and that contain the IoU, precision, and recall between the matched
        instances. For predicted instances not matched to any target, the metric values are set to zero.

    Raises:
            ValueError: If the the lengths of :code:`target` and :code:`prediction` lengths do not match or if the
                :code:`target` or :code:`prediction` instance IDs are not consecutive starting from zero.

    Shape:
        - :code:`target`: :math:`(N)`
        - :code:`prediction`: :math:`(N)`
        - Output: The first tensor in the output tuple has shape :math:`(P)` and the second shape :math:`(T)`.

        | where
        |
        | :math:`N = \text{ number of points}`
        | :math:`P = \text{ number of predicted instances}`
        | :math:`T = \text{ number of target instances}`
    """

    device = target.device

    if len(target) != len(prediction):
        raise ValueError("Target and prediction must have the same length.")

    target_ids = torch.unique(target)
    target_ids = target_ids[target_ids != invalid_instance_id]
    predicted_ids = torch.unique(prediction)
    predicted_ids = predicted_ids[predicted_ids != invalid_instance_id]

    if target_ids.min() != 0 or target_ids.max() != len(target_ids) - 1:
        raise ValueError("The target instance IDs must be consecutive, starting with zero.")

    if len(predicted_ids) > 0 and (predicted_ids.min() != 0 or predicted_ids.max() != len(predicted_ids) - 1):
        raise ValueError("The predicted instance IDs must be consecutive, starting with zero.")

    matched_target_ids = torch.full(
        (len(predicted_ids),), fill_value=invalid_instance_id, device=device, dtype=torch.long
    )
    matched_predicted_ids = torch.full(
        (len(target_ids),), fill_value=invalid_instance_id, device=device, dtype=torch.long
    )
    metrics = {
        "iou": torch.zeros(len(predicted_ids), device=device, dtype=torch.float),
        "precision": torch.zeros(len(predicted_ids), device=device, dtype=torch.float),
        "recall": torch.zeros(len(predicted_ids), device=device, dtype=torch.float),
    }

    for target_id in target_ids:
        predicted_ids_for_target = prediction[(target == target_id) & (prediction != invalid_instance_id)]
        if len(predicted_ids_for_target) == 0:
            continue
        overlapping_predicted_ids, overlapping_point_count = torch.unique(predicted_ids_for_target, return_counts=True)
        predicted_id = overlapping_predicted_ids[torch.argmax(overlapping_point_count)]
        true_positives = torch.logical_and((target == target_id), (prediction == predicted_id)).sum().float()
        false_positives = torch.logical_and((target != target_id), (prediction == predicted_id)).sum().float()
        false_negatives = torch.logical_and((target == target_id), (prediction != predicted_id)).sum().float()
        iou = true_positives / (true_positives + false_positives + false_negatives)

        if iou > iou_treshold:
            matched_target_ids[predicted_id] = target_id
            matched_predicted_ids[target_id] = predicted_id
            metrics["iou"][predicted_id] = iou
            metrics["precision"][predicted_id] = true_positives / (true_positives + false_positives)
            metrics["recall"][predicted_id] = true_positives / (true_positives + false_negatives)

    return matched_target_ids, matched_predicted_ids, metrics
