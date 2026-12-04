"""Numerically stable binary cross entropy from logits."""

import numpy as np

from nanotorch.tensor import Tensor


class BCEWithLogitsLoss:
    """Binary cross entropy on logits with none, sum or mean reduction.

    Logits and targets must have equal shapes. Both can receive gradients.
    Weight and pos_weight are not supported. An empty mean returns NaN.
    """

    def __init__(self, reduction: str = "mean") -> None:
        if reduction not in ("none", "sum", "mean"):
            raise ValueError("reduction must be 'none', 'sum', or 'mean'")
        self.reduction = reduction

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Compute stable per-element loss and apply the configured reduction."""
        if not isinstance(logits, Tensor) or not isinstance(target, Tensor):
            raise TypeError("logits and target must be Tensor objects")
        if logits.shape != target.shape:
            raise ValueError("logits and target must have the same shape")
        x, y = logits.data.copy(), target.data.copy()
        z = np.exp(-np.abs(x))
        sigmoid = np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))
        values = np.maximum(x, 0) - x * y + np.log1p(z)
        out = Tensor(values, requires_grad=logits.requires_grad or target.requires_grad,
                     _children=(logits, target), _op="bce_logits")

        def _backward() -> None:
            if out.grad is None:
                return
            if logits.requires_grad:
                grad = out.grad * (sigmoid - y)
                logits.grad = grad if logits.grad is None else logits.grad + grad
            if target.requires_grad:
                grad = -out.grad * x
                target.grad = grad if target.grad is None else target.grad + grad

        out._backward = _backward
        if self.reduction == "none":
            return out
        if self.reduction == "sum":
            return out.sum()
        if out.size == 0:
            return out.sum() * float("nan")
        return out.mean()

    def __call__(self, logits: Tensor, target: Tensor) -> Tensor:
        """Evaluate the loss."""
        return self.forward(logits, target)
