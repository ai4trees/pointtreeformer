from typing import Optional, Tuple

import torch


def scatter_sum(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = ...,
    out: Optional[torch.Tensor] = ...,
    dim_size: Optional[int] = ...,
) -> torch.Tensor:
    ...
