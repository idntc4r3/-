"""Mean squared error loss."""

from nanotorch.tensor import Tensor


class MSELoss:
    """Squared prediction error with none, sum or mean reduction.

    Inputs are Tensor objects and may have broadcast-compatible shapes. Both
    participate in autograd if they request gradients. Mean over an empty
    result returns NaN, matching PyTorch's numerical result.
    """

    def __init__(self, reduction: str = "mean") -> None:
        if reduction not in ("none", "sum", "mean"):
            raise ValueError("reduction must be 'none', 'sum', or 'mean'")
        self.reduction = reduction

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Compute squared errors and apply the configured reduction."""
        if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
            raise TypeError("prediction and target must be Tensor objects")
        difference = prediction - target
        squared = difference * difference
        if self.reduction == "none":
            return squared
        if self.reduction == "sum":
            return squared.sum()
        if squared.size == 0:
            return squared.sum() * float("nan")
        return squared.mean()

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Evaluate the loss."""
        return self.forward(prediction, target)
