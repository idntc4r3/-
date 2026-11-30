"""Check gradient reset for individual layers and composed networks."""

import numpy as np
import pytest
import torch

from nanotorch.nn import Embedding, LayerNorm, Linear, ReLU, Sequential
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("factory,input_data", [
    (lambda: Linear(2, 3), [[1.0, 2.0]]),
    (lambda: LayerNorm(2), [[1.0, 2.0]]),
    (lambda: Embedding(3, 2), [1, 1]),
])
def test_reset_individual_layer(factory, input_data):
    layer = factory()
    layer(input_data if isinstance(layer, Embedding) else Tensor(input_data)).sum().backward()
    assert all(p.grad is not None for p in layer.parameters())
    layer.zero_grad()
    assert all(p.grad is None for p in layer.parameters())


@pytest.mark.parametrize("set_to_none", [True, False])
def test_network_reset_matches_pytorch_and_next_backward(set_to_none):
    layer = Linear(2, 2)
    model = Sequential(layer, ReLU())
    ref = torch.nn.Sequential(torch.nn.Linear(2, 2, dtype=torch.float64), torch.nn.ReLU())
    with torch.no_grad():
        ref[0].weight.copy_(torch.from_numpy(layer.weight.data))
        ref[0].bias.copy_(torch.from_numpy(layer.bias.data))
    data = np.array([[1.0, 2.0], [2.0, -3.0]])
    model(Tensor(data)).sum().backward()
    ref(torch.tensor(data)).sum().backward()
    model.zero_grad(set_to_none=set_to_none)
    ref.zero_grad(set_to_none=set_to_none)
    for p, q in zip(model.parameters(), ref.parameters()):
        if set_to_none:
            assert p.grad is None and q.grad is None
        else:
            np.testing.assert_array_equal(p.grad, q.grad.numpy())
    model(Tensor(data)).sum().backward()
    ref(torch.tensor(data)).sum().backward()
    for p, q in zip(model.parameters(), ref.parameters()):
        np.testing.assert_allclose(p.grad, q.grad.numpy(), atol=1e-12)


def test_nested_and_shared_parameters_and_missing_gradients():
    shared = Linear(2, 2)
    model = Sequential(shared, Sequential(ReLU(), shared))
    model(Tensor([[1.0, 2.0]])).sum().backward()
    shared.bias.grad = None
    model.zero_grad(set_to_none=False)
    np.testing.assert_array_equal(shared.weight.grad, np.zeros_like(shared.weight.data))
    assert shared.bias.grad is None
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())


def test_read_only_gradient_can_be_zeroed():
    layer = Linear(2, 2)
    layer.bias.grad = np.broadcast_to(np.array(1.0), (2,))
    layer.zero_grad(set_to_none=False)
    np.testing.assert_array_equal(layer.bias.grad, [0.0, 0.0])
