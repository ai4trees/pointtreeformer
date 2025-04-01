from typing import Optional

import torch


def knn(
    x: torch.Tensor,
    y: torch.Tensor,
    k: int,
    batch_x: Optional[torch.Tensor] = ...,
    batch_y: Optional[torch.Tensor] = ...,
    cosine: bool = ...,
    num_workers: int = ...,
    batch_size: Optional[int] = ...,
) -> torch.Tensor:
    ...
