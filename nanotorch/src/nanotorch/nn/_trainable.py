"""Shared gradient management for parameter-bearing layers."""

from abc import ABC, abstractmethod

import numpy as np

from nanotorch.tensor import Tensor


class Trainable(ABC):
    """Provide gradient reset for layers exposing parameters()."""

    @abstractmethod
    def parameters(self) -> list[Tensor]:
        """Return this layer's parameters."""

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear accumulated parameter gradients before a training step.

        With set_to_none=False existing gradients become zero arrays; missing
        gradients remain None. Writable arrays are reset in place.
        """
        if not isinstance(set_to_none, bool):
            raise TypeError("set_to_none must be a bool")
        for parameter in self.parameters():
            if parameter.grad is None:
                continue
            if set_to_none:
                parameter.grad = None
            elif parameter.grad.flags.writeable:
                parameter.grad[...] = 0
            else:
                parameter.grad = np.zeros_like(parameter.grad)
