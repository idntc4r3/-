"""GELU values and gradients compared with PyTorch's tanh approximation."""

import numpy as np
import pytest
import torch

from nanotorch.nn import GELU, Linear, Sequential
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("data", [0.0, [-3.0, -1.0, 0.0, 1.0, 3.0],
                                   [[-4.0, 0.5], [2.0, -0.1]]])
def test_values_and_gradients_match_pytorch(data):
    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, dtype=torch.float64, requires_grad=True)
    y, ty = GELU()(x), torch.nn.GELU(approximate="tanh")(tx)
    seed = np.full(y.shape, 1.7)
    y.backward(seed)
    ty.backward(torch.tensor(seed, dtype=torch.float64))
    np.testing.assert_allclose(y.data, ty.detach().numpy(), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-11, atol=1e-12)


def test_linear_chain_gradients():
    data = np.array([[1.0, -2.0], [-1.0, 3.0]])
    weights = np.array([[1.5, -0.3], [-0.4, 0.9]])
    biases = np.array([0.5, -0.3])
    layer = Linear(2, 2)
    layer.weight.data[:] = weights
    layer.bias.data[:] = biases
    ref = torch.nn.Linear(2, 2, dtype=torch.float64)
    with torch.no_grad():
        ref.weight.copy_(torch.from_numpy(weights))
        ref.bias.copy_(torch.from_numpy(biases))
    x, tx = Tensor(data, requires_grad=True), torch.tensor(data, requires_grad=True)
    y = Sequential(layer, GELU())(x)
    ty = torch.nn.functional.gelu(ref(tx), approximate="tanh")
    y.sum().backward()
    ty.sum().backward()
    np.testing.assert_allclose(y.data, ty.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(layer.weight.grad, ref.weight.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(layer.bias.grad, ref.bias.grad.numpy(), atol=1e-12)


def test_repeated_backward_and_no_parameters():
    layer = GELU()
    assert layer.parameters() == []
    assert not layer(Tensor([1.0])).requires_grad
    x = Tensor([-2.0, 0.0, 2.0], requires_grad=True)
    y = layer(x)
    y.backward([1.0, 2.0, 3.0])
    first = x.grad.copy()
    y.backward([1.0, 2.0, 3.0])
    np.testing.assert_allclose(x.grad, 2 * first, atol=1e-12)


def test_rejects_non_tensor():
    with pytest.raises(TypeError):
        GELU()([1.0])
