from typing import Optional
import torch


def radius(
    x: torch.Tensor,
    y: torch.Tensor,
    r: float,
    batch_x: Optional[torch.Tensor] = ...,
    batch_y: Optional[torch.Tensor] = ...,
    max_num_neighbors: int = ...,
    num_workers: int = 1,
    batch_size: Optional[int] = ...,
) -> torch.Tensor:
    ...
