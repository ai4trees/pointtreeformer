"""Metaclass to implement the singleton pattern."""

__all__ = ["Singleton"]

from typing import Any, Dict, Type


class Singleton(type):
    """
    This class implements the singleton pattern. To define a singleton, set this class as your singleton's metaclass.
    """

    _instances: Dict[Type, Any] = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]
