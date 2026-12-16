"""Helpers for supervised minibatch training."""

from collections.abc import Callable, Iterable
from typing import Any

from nanotorch.tensor import Tensor


def train_epoch(
    model: Callable[[Tensor], Tensor], batches: Iterable[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor], optimizer: Any,
) -> float:
    """Train for one epoch and return the sample-weighted mean batch loss.

    Each batch must contain input and target tensors with a leading sample
    dimension. The loss function must return a scalar mean for the batch.
    The optimizer must expose ``zero_grad`` and ``step``. If the model has a
    ``train`` method it is switched to training mode. Empty epochs are invalid.
    """
    set_training = getattr(model, "train", None)
    if callable(set_training):
        set_training(True)
    total_loss = 0.0
    total_samples = 0
    for inputs, targets in batches:
        if not isinstance(inputs, Tensor) or not isinstance(targets, Tensor):
            raise TypeError("batches must contain input and target Tensor objects")
        if inputs.ndim == 0 or targets.ndim == 0 or inputs.shape[0] != targets.shape[0]:
            raise ValueError("input and target batches must share a leading sample dimension")
        size = inputs.shape[0]
        if size == 0:
            raise ValueError("batches must not be empty")
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        if not isinstance(loss, Tensor) or loss.shape != ():
            raise ValueError("loss must be a scalar Tensor representing a batch mean")
        total_loss += loss.item() * size
        total_samples += size
        loss.backward()
        optimizer.step()
    if total_samples == 0:
        raise ValueError("cannot train on an empty epoch")
    return total_loss / total_samples


def evaluate_epoch(
    model: Callable[[Tensor], Tensor], batches: Iterable[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
) -> float:
    """Return sample-weighted mean loss without updating parameters or gradients.

    Batches must contain input and target tensors, and the loss must be a
    scalar batch mean. Mode-aware models are switched to evaluation and their
    original top-level training mode is restored, even if evaluation fails.
    Computation graphs are created temporarily because NanoTorch has no
    global no-gradient context. An empty epoch raises ValueError.
    """
    previous_mode = getattr(model, "training", None)
    set_mode = getattr(model, "train", None)
    set_evaluation = getattr(model, "eval", None)
    if callable(set_evaluation):
        set_evaluation()
    try:
        total_loss = 0.0
        total_samples = 0
        for inputs, targets in batches:
            if not isinstance(inputs, Tensor) or not isinstance(targets, Tensor):
                raise TypeError("batches must contain input and target Tensor objects")
            if inputs.ndim == 0 or targets.ndim == 0 or inputs.shape[0] != targets.shape[0]:
                raise ValueError("input and target batches must share a leading sample dimension")
            size = inputs.shape[0]
            if size == 0:
                raise ValueError("batches must not be empty")
            loss = loss_fn(model(inputs), targets)
            if not isinstance(loss, Tensor) or loss.shape != ():
                raise ValueError("loss must be a scalar Tensor representing a batch mean")
            total_loss += loss.item() * size
            total_samples += size
        if total_samples == 0:
            raise ValueError("cannot evaluate an empty epoch")
        return total_loss / total_samples
    finally:
        if isinstance(previous_mode, bool) and callable(set_mode) and callable(set_evaluation):
            set_mode(previous_mode)
