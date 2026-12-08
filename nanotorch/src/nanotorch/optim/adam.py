"""Adaptive moment estimation optimizer."""

from collections.abc import Iterable

import numpy as np

from nanotorch.tensor import Tensor


class Adam:
    """Adam with coupled weight decay, optional AMSGrad and maximization.

    A parameter with no gradient is skipped, including its step counter.
    Parameter groups and optimizer serialization are not supported.
    """

    def __init__(
        self, params: Iterable[Tensor], lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
        weight_decay: float = 0, amsgrad: bool = False, maximize: bool = False,
    ) -> None:
        if not lr >= 0 or not eps >= 0 or not weight_decay >= 0:
            raise ValueError("learning rate, epsilon and weight decay must be non-negative")
        if len(betas) != 2 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError("each beta must be in [0, 1)")
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer received an empty parameter list")
        if any(not isinstance(p, Tensor) for p in self.params):
            raise TypeError("optimizer parameters must be Tensor objects")
        self.lr, self.betas, self.eps = lr, betas, eps
        self.weight_decay, self.amsgrad, self.maximize = weight_decay, amsgrad, maximize
        self._state: dict[Tensor, tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}

    def step(self) -> None:
        """Update parameters in place using bias-corrected moment estimates."""
        beta1, beta2 = self.betas
        for param in self.params:
            if param.grad is None:
                continue
            grad = -param.grad if self.maximize else param.grad
            grad = self._apply_weight_decay(param, grad)
            if param not in self._state:
                self._state[param] = (0, np.zeros_like(param.data), np.zeros_like(param.data),
                                      np.zeros_like(param.data))
            step, first, second, maximum = self._state[param]
            step += 1
            first = beta1 * first + (1 - beta1) * grad
            second = beta2 * second + (1 - beta2) * grad * grad
            if self.amsgrad:
                maximum = np.maximum(maximum, second)
                variance = maximum
            else:
                variance = second
            denominator = np.sqrt(variance / (1 - beta2 ** step)) + self.eps
            param.data[...] -= self.lr * (first / (1 - beta1 ** step)) / denominator
            self._state[param] = (step, first, second, maximum)

    def _apply_weight_decay(self, param: Tensor, grad: np.ndarray) -> np.ndarray:
        """Apply coupled weight decay to the gradient."""
        return grad + self.weight_decay * param.data if self.weight_decay else grad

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
