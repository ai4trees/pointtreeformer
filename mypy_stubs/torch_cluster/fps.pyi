from typing import Optional, Union, List

import torch


def fps(
    src: torch.Tensor,
    batch: Optional[torch.Tensor] = ...,
    ratio: Optional[Union[torch.Tensor, float]] = ...,
    random_start: bool = ...,
    batch_size: Optional[int] = ...,
    ptr: Optional[Union[torch.Tensor, List[int]]] = ...,
) -> torch.Tensor:
    ...
