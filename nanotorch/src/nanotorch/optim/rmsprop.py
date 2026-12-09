"""Root mean square propagation optimizer."""

from collections.abc import Iterable

import numpy as np

from nanotorch.tensor import Tensor


class RMSprop:
    """RMSprop with optional momentum, centered variance, and weight decay.

    Parameters without gradients are skipped. Parameter groups and optimizer
    serialization are not currently supported.
    """

    def __init__(
        self, params: Iterable[Tensor], lr: float = 0.01, alpha: float = 0.99,
        eps: float = 1e-8, weight_decay: float = 0, momentum: float = 0,
        centered: bool = False, maximize: bool = False,
    ) -> None:
        if any(not value >= 0 for value in (lr, alpha, eps, weight_decay, momentum)):
            raise ValueError("learning rate, alpha, epsilon, weight decay and momentum must be non-negative")
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer received an empty parameter list")
        if any(not isinstance(p, Tensor) for p in self.params):
            raise TypeError("optimizer parameters must be Tensor objects")
        self.lr, self.alpha, self.eps = lr, alpha, eps
        self.weight_decay, self.momentum = weight_decay, momentum
        self.centered, self.maximize = centered, maximize
        self._state: dict[Tensor, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def step(self) -> None:
        """Update parameters in place from their running squared gradients."""
        for param in self.params:
            if param.grad is None:
                continue
            grad = -param.grad if self.maximize else param.grad
            if self.weight_decay:
                grad = grad + self.weight_decay * param.data
            if param not in self._state:
                self._state[param] = (np.zeros_like(param.data), np.zeros_like(param.data),
                                      np.zeros_like(param.data))
            square, average, buffer = self._state[param]
            square = self.alpha * square + (1 - self.alpha) * grad * grad
            if self.centered:
                average = self.alpha * average + (1 - self.alpha) * grad
                denominator = np.sqrt(square - average * average) + self.eps
            else:
                denominator = np.sqrt(square) + self.eps
            if self.momentum:
                buffer = self.momentum * buffer + grad / denominator
                update = buffer
            else:
                update = grad / denominator
            param.data[...] -= self.lr * update
            self._state[param] = (square, average, buffer)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear accumulated gradients or replace them with zero arrays."""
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
