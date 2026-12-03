"""Farthest point sampling."""

__all__ = ["farthest_point_sampling"]

from typing import Literal, Optional

import torch
import torch.nn.functional as F

from pointtorch.operations.torch import knn_search


def farthest_point_sampling(  # pylint: disable=too-many-locals
    points: torch.Tensor,
    k: int,
    initialization: Optional[torch.Tensor] = None,
    include_initialization_in_output: bool = True,
    distance_metric: Literal["euclidean", "cosine"] = "euclidean",
):
    """
    Selects a subset of points using farthest point sampling (FPS). Starting from an optional set of initialization
    points, FPS iteratively adds the point with the greatest distance to the currently selected set until
    :code:`k` additional points have been sampled.

    Args:
        points: Input points from which to sample.
        k: Number of additional points to sample.
        initialization: Indices of points that are treated as already selected before FPS starts. These points are
            included in the returned indices and are not counted towards :code:`k`.
        include_initialization_in_output: Whether the initialization indices should be included in the output.
        distance_metric: Distance metric used to determine the farthest point: :code:`"euclidean"` | :code:`"cosine"`.

    Returns:
        Indices of the selected points.

    Shape:
        - :code:`points`: :math:`(N, D)`
        - :code:`initialization`: :math:`(I)`
        - Output: :math:`(I + K')`

        | where
        |
        | :math:`N` = number of input points
        | :math:`D` = number of point dimensions
        | :math:`I` = number of initialization points
        | :math:`K' = min(k, N - I)` = number of sampled points
    """
    if distance_metric not in ("euclidean", "cosine"):
        raise ValueError(f"Unsupported distance metric '{distance_metric}'. Available metrics: 'euclidean', 'cosine'.")

    if initialization is not None:
        if len(initialization) > len(points):
            raise ValueError("Initialization cannot contain more elements than input points.")
        k = min(k, len(points) - len(initialization))
    else:
        k = min(k, len(points))

    device = points.device

    is_center = torch.zeros(len(points), device=device, dtype=torch.bool)

    if initialization is not None:
        is_center[initialization] = True

        centers = points[is_center]

        if distance_metric == "euclidean":
            _, distances_to_nearest_center = knn_search(
                centers,
                points,
                torch.zeros(len(centers), dtype=torch.long, device=points.device),
                torch.zeros(len(points), dtype=torch.long, device=points.device),
                torch.tensor([len(centers)], dtype=torch.long, device=points.device),
                torch.tensor([len(points)], dtype=torch.long, device=points.device),
                k=1,
                return_sorted=False,
            )
            distances_to_nearest_center = distances_to_nearest_center.squeeze(-1)
        else:
            normalized_centers = F.normalize(centers, dim=1)
            normalized_points = F.normalize(points, dim=1)
            distances_to_nearest_center = (1 - normalized_points @ normalized_centers.T).min(dim=1).values
    else:
        distances_to_nearest_center = torch.full(
            (len(points),), fill_value=torch.inf, device=device, dtype=points.dtype
        )

    for _ in range(k):
        # Select the point farthest from all current centers
        farthest_point = torch.argmax(distances_to_nearest_center)
        is_center[farthest_point] = True

        # Recalculate distances from all points to the new center
        if distance_metric == "euclidean":
            point_distances = torch.linalg.norm(points - points[farthest_point], dim=1)  # pylint: disable=not-callable
        else:
            normalized_center = F.normalize(points[farthest_point].unsqueeze(0), dim=1)
            normalized_points = F.normalize(points, dim=1)
            point_distances = 1 - (normalized_points @ normalized_center.T).squeeze(1)

        new_distances = torch.minimum(point_distances, distances_to_nearest_center)
        distances_to_nearest_center = new_distances

    if not include_initialization_in_output and initialization is not None:
        is_center[initialization] = False

    selected_indices = torch.nonzero(is_center, as_tuple=False).flatten()

    return selected_indices
