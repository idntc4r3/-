"""Categorical cross entropy for integer class labels."""

from typing import Any

import numpy as np

from nanotorch.tensor import Tensor


class CrossEntropyLoss:
    """Cross entropy from logits with integer class labels.

    Supports logits of shape (classes,) or (batch, classes) and scalar or
    batch-shaped labels, respectively. Reduction can be none, sum or mean.
    Class weights, ignored labels, probability targets and spatial inputs are
    not supported. An empty batch has NaN mean and zero sum.
    """

    def __init__(self, reduction: str = "mean") -> None:
        if reduction not in ("none", "sum", "mean"):
            raise ValueError("reduction must be 'none', 'sum', or 'mean'")
        self.reduction = reduction

    def forward(self, logits: Tensor, target: Any) -> Tensor:
        """Compute negative log probabilities for the target classes."""
        if not isinstance(logits, Tensor):
            raise TypeError("logits must be a Tensor")
        if logits.ndim not in (1, 2) or logits.shape[-1] == 0:
            raise ValueError("logits must have shape (C,) or (N, C) with C > 0")
        indices = np.asarray(target)
        expected = () if logits.ndim == 1 else (logits.shape[0],)
        if indices.shape != expected:
            raise ValueError(f"target shape must be {expected}, got {indices.shape}")
        if not np.issubdtype(indices.dtype, np.integer):
            if isinstance(target, list) and not target:
                indices = np.array([], dtype=np.int64)
            else:
                raise TypeError("class labels must be integers")
        if np.any(indices < 0) or np.any(indices >= logits.shape[-1]):
            raise IndexError("class label out of range")
        indices = indices.astype(np.intp, copy=True)
        log_probabilities = logits.log_softmax(-1)
        selected = log_probabilities[indices] if logits.ndim == 1 else log_probabilities[np.arange(logits.shape[0]), indices]
        losses = -selected
        if self.reduction == "none":
            return losses
        if self.reduction == "sum":
            return losses.sum()
        if losses.size == 0:
            return losses.sum() * float("nan")
        return losses.mean()

    def __call__(self, logits: Tensor, target: Any) -> Tensor:
        """Evaluate the loss."""
        return self.forward(logits, target)
