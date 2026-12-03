"""Cross-entropy loss and gradients compared against PyTorch."""

import numpy as np
import pytest
import torch

from nanotorch.loss import CrossEntropyLoss
from nanotorch.nn import Linear
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("logits,targets", [
    (np.array([1.2, -0.5, 2.3]), 2),
    (np.array([[1.0, -0.3, 0.2], [-3.0, 0.4, 1.2], [4.0, -1.0, 2.0]]), [2, 1, 1]),
    (np.array([[1000.0, -1000.0, 0.0], [-1001.0, -1000.0, -3000.0]]), [1, 2]),
])
def test_values_and_gradients_match_pytorch(reduction, logits, targets):
    x, tx = Tensor(logits, requires_grad=True), torch.tensor(logits, requires_grad=True)
    y = CrossEntropyLoss(reduction)(x, targets)
    ty = torch.nn.CrossEntropyLoss(reduction=reduction)(tx, torch.tensor(targets))
    seed = np.full(y.shape, 1.7)
    y.backward(seed)
    ty.backward(torch.tensor(seed, dtype=torch.float64))
    np.testing.assert_allclose(y.data, ty.detach().numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_empty_batch(reduction):
    data = np.empty((0, 3))
    x, tx = Tensor(data, requires_grad=True), torch.tensor(data, requires_grad=True)
    y = CrossEntropyLoss(reduction)(x, np.array([], dtype=np.int64))
    ty = torch.nn.CrossEntropyLoss(reduction=reduction)(tx, torch.tensor([], dtype=torch.int64))
    np.testing.assert_allclose(y.data, ty.detach().numpy(), equal_nan=True)
    y.backward()
    ty.backward(torch.ones_like(ty))
    np.testing.assert_allclose(x.grad, tx.grad.numpy())


def test_repeated_backward_and_linear_layer():
    layer = Linear(2, 3)
    x = Tensor([[1.0, 2.0], [-1.0, 1.0]])
    loss = CrossEntropyLoss()(layer(x), [2, 0])
    loss.backward()
    first = layer.weight.grad.copy()
    loss.backward()
    np.testing.assert_allclose(layer.weight.grad, 2 * first)


@pytest.mark.parametrize("targets", [[-1, 0], [1, 3], [0.0, 1.0], [0]])
def test_rejects_bad_targets(targets):
    with pytest.raises((TypeError, ValueError, IndexError)):
        CrossEntropyLoss()(Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), targets)


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        CrossEntropyLoss("invalid")
    with pytest.raises(ValueError):
        CrossEntropyLoss()(Tensor([[]]), [])
    with pytest.raises(TypeError):
        CrossEntropyLoss()([[1.0, 2.0]], [0])
