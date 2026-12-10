"""Adaptive gradient optimizer."""

from collections.abc import Iterable

import numpy as np

from nanotorch.tensor import Tensor


class Adagrad:
    """Adagrad with learning rate decay and coupled weight decay.

    Parameters without gradients are skipped, including their step counters.
    Parameter groups and optimizer serialization are not currently supported.
    """

    def __init__(
        self, params: Iterable[Tensor], lr: float = 0.01, lr_decay: float = 0,
        weight_decay: float = 0, initial_accumulator_value: float = 0,
        eps: float = 1e-10, maximize: bool = False,
    ) -> None:
        if any(not value >= 0 for value in (
            lr, lr_decay, weight_decay, initial_accumulator_value, eps
        )):
            raise ValueError("learning rate, decay values, initial accumulator and epsilon must be non-negative")
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer received an empty parameter list")
        if any(not isinstance(p, Tensor) for p in self.params):
            raise TypeError("optimizer parameters must be Tensor objects")
        self.lr, self.lr_decay, self.weight_decay = lr, lr_decay, weight_decay
        self.initial_accumulator_value, self.eps, self.maximize = (
            initial_accumulator_value, eps, maximize
        )
        self._state: dict[Tensor, tuple[int, np.ndarray]] = {}

    def step(self) -> None:
        """Update parameters using their accumulated squared gradients."""
        for param in self.params:
            if param.grad is None:
                continue
            grad = -param.grad if self.maximize else param.grad
            if self.weight_decay:
                grad = grad + self.weight_decay * param.data
            if param not in self._state:
                self._state[param] = (0, np.full_like(param.data, self.initial_accumulator_value))
            step, accumulated = self._state[param]
            step += 1
            accumulated = accumulated + grad * grad
            rate = self.lr / (1 + (step - 1) * self.lr_decay)
            param.data[...] -= rate * grad / (np.sqrt(accumulated) + self.eps)
            self._state[param] = (step, accumulated)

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
