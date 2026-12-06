"""Stochastic gradient descent with optional momentum."""

from collections.abc import Iterable

import numpy as np

from nanotorch.tensor import Tensor


class SGD:
    """Update tensors using SGD, optionally with momentum and weight decay.

    Parameters without gradients are skipped, including weight decay. Momentum
    buffers are initialized from the first gradient, as in PyTorch. Parameter
    groups and optimizer serialization are not currently supported.
    """

    def __init__(
        self, params: Iterable[Tensor], lr: float = 0.001, momentum: float = 0,
        dampening: float = 0, weight_decay: float = 0, nesterov: bool = False,
        maximize: bool = False,
    ) -> None:
        if lr < 0 or momentum < 0 or weight_decay < 0:
            raise ValueError("learning rate, momentum and weight decay must be non-negative")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires positive momentum and zero dampening")
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer received an empty parameter list")
        if any(not isinstance(p, Tensor) for p in self.params):
            raise TypeError("optimizer parameters must be Tensor objects")
        self.lr, self.momentum, self.dampening = lr, momentum, dampening
        self.weight_decay, self.nesterov, self.maximize = weight_decay, nesterov, maximize
        self._buffers: dict[Tensor, np.ndarray] = {}

    def step(self) -> None:
        """Update each parameter that has a gradient in place."""
        for param in self.params:
            if param.grad is None:
                continue
            grad = -param.grad if self.maximize else param.grad
            if self.weight_decay:
                grad = grad + self.weight_decay * param.data
            if self.momentum:
                if param not in self._buffers:
                    self._buffers[param] = grad.copy()
                else:
                    self._buffers[param] = (
                        self.momentum * self._buffers[param] + (1 - self.dampening) * grad
                    )
                buffer = self._buffers[param]
                grad = grad + self.momentum * buffer if self.nesterov else buffer
            param.data[...] -= self.lr * grad

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients, either setting them to None or zeroing arrays."""
        if not isinstance(set_to_none, bool):
            raise TypeError("set_to_none must be a bool")
        for param in self.params:
            if param.grad is None:
                continue
            if set_to_none:
                param.grad = None
            elif param.grad.flags.writeable:
                param.grad[...] = 0
            else:
                param.grad = np.zeros_like(param.grad)
