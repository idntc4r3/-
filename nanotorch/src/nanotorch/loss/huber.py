"""Huber loss for regression with configurable transition point."""

import numpy as np

from nanotorch.tensor import Tensor, unbroadcast


class HuberLoss:
    """Quadratic error near zero and linear error outside ``delta``.

    Inputs can broadcast and both receive gradients. An empty mean is NaN.
    """

    def __init__(self, reduction: str = "mean", delta: float = 1.0) -> None:
        if reduction not in ("none", "sum", "mean"):
            raise ValueError("reduction must be 'none', 'sum', or 'mean'")
        if not delta > 0:
            raise ValueError("delta must be positive")
        self.reduction = reduction
        self.delta = delta

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Compute Huber error and apply the configured reduction."""
        if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
            raise TypeError("prediction and target must be Tensor objects")
        error = prediction.data - target.data
        magnitude = np.abs(error)
        quadratic = np.minimum(magnitude, self.delta)
        values = 0.5 * quadratic ** 2 + self.delta * (magnitude - quadratic)
        derivative = np.clip(error, -self.delta, self.delta)
        out = Tensor(values, requires_grad=prediction.requires_grad or target.requires_grad,
                     _children=(prediction, target), _op="huber")

        def _backward() -> None:
            if out.grad is None:
                return
            if prediction.requires_grad:
                grad = unbroadcast(out.grad * derivative, prediction.shape)
                prediction.grad = grad if prediction.grad is None else prediction.grad + grad
            if target.requires_grad:
                grad = unbroadcast(-out.grad * derivative, target.shape)
                target.grad = grad if target.grad is None else target.grad + grad

        out._backward = _backward
        if self.reduction == "none":
            return out
        if self.reduction == "sum":
            return out.sum()
        if out.size == 0:
            return out.sum() * float("nan")
        return out.mean()

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Evaluate the loss."""
        return self.forward(prediction, target)
