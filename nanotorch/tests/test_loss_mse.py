"""MSE loss values and gradients compared with PyTorch."""

import warnings

import numpy as np
import pytest
import torch

from nanotorch.loss import MSELoss
from nanotorch.nn import Linear
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("shape,target_shape", [((3,), (3,)), ((2, 3), (2, 3)), ((2, 3), (1, 3)), ((), ())])
def test_values_and_gradients_match_pytorch(reduction, shape, target_shape):
    rng = np.random.default_rng(42)
    values, labels = rng.normal(size=shape), rng.normal(size=target_shape)
    x, target = Tensor(values, requires_grad=True), Tensor(labels, requires_grad=True)
    tx = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    tt = torch.tensor(labels, dtype=torch.float64, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        y, ty = MSELoss(reduction)(x, target), torch.nn.MSELoss(reduction=reduction)(tx, tt)
    seed = rng.normal(size=y.shape)
    y.backward(seed)
    ty.backward(torch.tensor(seed, dtype=torch.float64))
    np.testing.assert_allclose(y.data, ty.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(target.grad, tt.grad.numpy(), atol=1e-12)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_empty_input_matches_pytorch(reduction):
    x, target = Tensor(np.empty(0), requires_grad=True), Tensor(np.empty(0))
    tx, tt = torch.tensor([], dtype=torch.float64, requires_grad=True), torch.tensor([], dtype=torch.float64)
    y = MSELoss(reduction)(x, target)
    ty = torch.nn.MSELoss(reduction=reduction)(tx, tt)
    np.testing.assert_allclose(y.data, ty.detach().numpy(), equal_nan=True)
    y.backward()
    ty.backward(torch.ones_like(ty))
    np.testing.assert_allclose(x.grad, tx.grad.numpy())


def test_linear_loss_gradient_and_invalid_reduction():
    layer = Linear(2, 1)
    x = Tensor([[1.0, 2.0], [-1.0, 1.0]])
    MSELoss()(layer(x), Tensor([[1.0], [2.0]])).backward()
    assert layer.weight.grad.shape == layer.weight.shape
    with pytest.raises(ValueError):
        MSELoss("invalid")
    with pytest.raises(TypeError):
        MSELoss()(x, [1.0])
