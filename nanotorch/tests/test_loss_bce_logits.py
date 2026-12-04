"""Binary cross entropy with logits compared against PyTorch."""

import numpy as np
import pytest
import torch

from nanotorch.loss import BCEWithLogitsLoss
from nanotorch.nn import Linear
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("data,labels", [
    (np.array(0.0), np.array(0.5)),
    (np.array([-2.0, 0.0, 3.0]), np.array([0.0, 1.0, 0.5])),
    (np.array([[1000.0, -1000.0], [-4.0, 3.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])),
])
def test_values_and_gradients_match_pytorch(reduction, data, labels):
    x, target = Tensor(data, requires_grad=True), Tensor(labels, requires_grad=True)
    tx = torch.tensor(data, dtype=torch.float64, requires_grad=True)
    tt = torch.tensor(labels, dtype=torch.float64, requires_grad=True)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        y = BCEWithLogitsLoss(reduction)(x, target)
        seed = np.full(y.shape, 1.7)
        y.backward(seed)
    ty = torch.nn.BCEWithLogitsLoss(reduction=reduction)(tx, tt)
    ty.backward(torch.tensor(seed, dtype=torch.float64))
    np.testing.assert_allclose(y.data, ty.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(target.grad, tt.grad.numpy(), atol=1e-12)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_empty_batch(reduction):
    x, target = Tensor(np.empty(0), requires_grad=True), Tensor(np.empty(0))
    tx = torch.tensor([], dtype=torch.float64, requires_grad=True)
    tt = torch.tensor([], dtype=torch.float64)
    y = BCEWithLogitsLoss(reduction)(x, target)
    ty = torch.nn.BCEWithLogitsLoss(reduction=reduction)(tx, tt)
    np.testing.assert_allclose(y.data, ty.detach().numpy(), equal_nan=True)
    y.backward()
    ty.backward(torch.ones_like(ty))
    np.testing.assert_allclose(x.grad, tx.grad.numpy())


def test_repeated_backward_and_linear_layer():
    layer = Linear(2, 1)
    loss = BCEWithLogitsLoss()(layer(Tensor([[1.0, 2.0], [-1.0, 1.0]])), Tensor([[1.0], [0.0]]))
    loss.backward()
    first = layer.weight.grad.copy()
    loss.backward()
    np.testing.assert_allclose(layer.weight.grad, 2 * first)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        BCEWithLogitsLoss("invalid")
    with pytest.raises(ValueError):
        BCEWithLogitsLoss()(Tensor([[1.0, 2.0]]), Tensor([1.0, 0.0]))
    with pytest.raises(TypeError):
        BCEWithLogitsLoss()(Tensor([1.0]), [1.0])
