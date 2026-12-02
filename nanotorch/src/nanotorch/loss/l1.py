"""Absolute error loss."""

from nanotorch.tensor import Tensor


class L1Loss:
    """Absolute prediction error with none, sum or mean reduction.

    Inputs may broadcast and both can receive gradients. The derivative at
    zero is zero; an empty mean returns NaN.
    """

    def __init__(self, reduction: str = "mean") -> None:
        if reduction not in ("none", "sum", "mean"):
            raise ValueError("reduction must be 'none', 'sum', or 'mean'")
        self.reduction = reduction

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Compute absolute errors and apply the configured reduction."""
        if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
            raise TypeError("prediction and target must be Tensor objects")
        errors = abs(prediction - target)
        if self.reduction == "none":
            return errors
        if self.reduction == "sum":
            return errors.sum()
        if errors.size == 0:
            return errors.sum() * float("nan")
        return errors.mean()

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Evaluate the loss."""
        return self.forward(prediction, target)
