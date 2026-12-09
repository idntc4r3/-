"""RMSprop update and training comparisons with PyTorch."""

import numpy as np
import pytest
import torch

from nanotorch import optim
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("options", [
    {}, {"alpha": 0.8, "eps": 1e-5}, {"weight_decay": 0.2},
    {"momentum": 0.9}, {"centered": True, "alpha": 0.8},
    {"centered": True, "momentum": 0.8, "weight_decay": 0.2, "maximize": True},
])
def test_steps_match_torch_with_missing_gradients(options):
    assert hasattr(optim, "RMSprop")
    params = [Tensor([2., -1.], True), Tensor([3.], True)]
    refs = [torch.tensor(p.data.copy(), requires_grad=True) for p in params]
    optimizer = optim.RMSprop(iter(params), lr=0.03, **options)
    reference = torch.optim.RMSprop(refs, lr=0.03, **options)
    for gradients in [([1., -2.], None), ([0.2, 0.3], [0.5]),
                      (None, [-2.]), ([-0.5, 1.], [0.1]), ([0., 0.], [0.])]:
        for p, q, grad in zip(params, refs, gradients):
            p.grad = None if grad is None else np.array(grad)
            q.grad = None if grad is None else torch.tensor(grad, dtype=torch.float64)
        optimizer.step()
        reference.step()
        for p, q in zip(params, refs):
            np.testing.assert_allclose(p.data, q.detach().numpy(), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("set_to_none", [True, False])
def test_training_and_reset_match_torch(set_to_none):
    assert hasattr(optim, "RMSprop")
    p = Tensor([2., -1.], True)
    q = torch.tensor([2., -1.], dtype=torch.float64, requires_grad=True)
    optimizer = optim.RMSprop([p], lr=0.01, momentum=0.5)
    reference = torch.optim.RMSprop([q], lr=0.01, momentum=0.5)
    for _ in range(5):
        optimizer.zero_grad(set_to_none=set_to_none)
        reference.zero_grad(set_to_none=set_to_none)
        ((p - Tensor([1., 3.])) ** 2).sum().backward()
        ((q - torch.tensor([1., 3.])) ** 2).sum().backward()
        optimizer.step()
        reference.step()
        np.testing.assert_allclose(p.data, q.detach().numpy(), rtol=1e-11, atol=1e-12)
    optimizer.zero_grad(set_to_none=set_to_none)
    if set_to_none:
        assert p.grad is None
    else:
        np.testing.assert_array_equal(p.grad, [0., 0.])


def test_read_only_and_absent_gradients():
    assert hasattr(optim, "RMSprop")
    p, untouched = Tensor([1., 2.], True), Tensor([3.], True)
    optimizer = optim.RMSprop([p, untouched], weight_decay=0.5)
    p.grad = np.broadcast_to(np.array(1.), (2,))
    optimizer.zero_grad(set_to_none=False)
    np.testing.assert_array_equal(p.grad, [0., 0.])
    optimizer.step()
    assert untouched.grad is None
    np.testing.assert_array_equal(untouched.data, [3.])


@pytest.mark.parametrize("kwargs", [
    {"lr": -1}, {"eps": -1}, {"weight_decay": -1},
    {"momentum": -1}, {"alpha": -0.1},
])
def test_invalid_hyperparameters(kwargs):
    assert hasattr(optim, "RMSprop")
    with pytest.raises(ValueError):
        optim.RMSprop([Tensor([1.], True)], **kwargs)


def test_invalid_parameters_and_reset():
    assert hasattr(optim, "RMSprop")
    with pytest.raises(ValueError):
        optim.RMSprop([])
    with pytest.raises(TypeError):
        optim.RMSprop([1])
    with pytest.raises(TypeError):
        optim.RMSprop([Tensor([1.], True)]).zero_grad(set_to_none="yes")
