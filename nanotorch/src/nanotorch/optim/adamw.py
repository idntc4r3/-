"""Adam with decoupled weight decay."""

from collections.abc import Iterable

import numpy as np

from nanotorch.optim.adam import Adam
from nanotorch.tensor import Tensor


class AdamW(Adam):
    """AdamW applies weight decay directly to parameters, not moment estimates.

    Parameters without gradients are skipped. Parameter groups and optimizer
    serialization are not currently supported.
    """

    def __init__(
        self, params: Iterable[Tensor], lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
        weight_decay: float = 0.01, amsgrad: bool = False, maximize: bool = False,
    ) -> None:
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                         amsgrad=amsgrad, maximize=maximize)

    def _apply_weight_decay(self, param: Tensor, grad: np.ndarray) -> np.ndarray:
        """Decay the parameter before the Adam update, without altering gradients."""
        if self.weight_decay:
            param.data[...] *= 1 - self.lr * self.weight_decay
        return grad
