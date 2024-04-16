""" Utilities used by several tests. """

__all__ = ["torch_devices"]

from typing import List

import torch


def torch_devices() -> List[torch.device]:
    """
    Returns:
        List of devices on which to test PyTorch operations.
    """

    devices = [torch.device("cpu")]
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        devices.append(torch.device("cuda:0"))
    return devices
