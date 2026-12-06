"""SGD behavior compared with the PyTorch optimizer."""

import numpy as np
import pytest
import torch

from nanotorch.tensor import Tensor


@pytest.mark.parametrize("options", [
    {}, {"momentum": 0.9}, {"momentum": 0.8, "dampening": 0.2},
    {"momentum": 0.9, "nesterov": True, "weight_decay": 0.1},
    {"weight_decay": 0.4, "maximize": True},
])
def test_multiple_steps_match_torch(options):
    from nanotorch.optim import SGD

    p = Tensor([2.0, -1.0], requires_grad=True)
    q = torch.tensor([2.0, -1.0], dtype=torch.float64, requires_grad=True)
    opt = SGD([p], lr=0.1, **options)
    ref = torch.optim.SGD([q], lr=0.1, **options)
    for gradient in ([1., -2.], [0.2, 0.3], None, [-0.5, 1.]):
        p.grad = None if gradient is None else np.array(gradient)
        q.grad = None if gradient is None else torch.tensor(gradient, dtype=torch.float64)
        opt.step()
        ref.step()
        np.testing.assert_allclose(p.data, q.detach().numpy(), atol=1e-12)


@pytest.mark.parametrize("set_to_none", [True, False])
def test_zero_grad_and_training_against_torch(set_to_none):
    from nanotorch.optim import SGD

    p = Tensor([2., -1.], requires_grad=True)
    q = torch.tensor([2., -1.], dtype=torch.float64, requires_grad=True)
    opt = SGD(iter([p]), lr=0.1)
    ref = torch.optim.SGD([q], lr=0.1)
    for _ in range(4):
        opt.zero_grad(set_to_none=set_to_none)
        ref.zero_grad(set_to_none=set_to_none)
        ((p - Tensor([1., 3.])) ** 2).sum().backward()
        ((q - torch.tensor([1., 3.])) ** 2).sum().backward()
        opt.step()
        ref.step()
        np.testing.assert_allclose(p.data, q.detach().numpy(), atol=1e-12)
    opt.zero_grad(set_to_none=set_to_none)
    ref.zero_grad(set_to_none=set_to_none)
    if set_to_none:
        assert p.grad is None and q.grad is None
    else:
        np.testing.assert_array_equal(p.grad, q.grad.numpy())


def test_missing_and_readonly_gradients_are_safe():
    from nanotorch.optim import SGD

    p, untouched = Tensor([1., 2.], True), Tensor([3.], True)
    opt = SGD([p, untouched], lr=0.1, weight_decay=0.5)
    p.grad = np.broadcast_to(np.array(2.), (2,))
    opt.zero_grad(set_to_none=False)
    np.testing.assert_array_equal(p.grad, [0., 0.])
    assert untouched.grad is None
    opt.step()
    np.testing.assert_array_equal(untouched.data, [3.])


@pytest.mark.parametrize("kwargs", [
    {"lr": -1}, {"lr": 0.1, "momentum": -0.1},
    {"lr": 0.1, "weight_decay": -0.1},
    {"lr": 0.1, "nesterov": True},
    {"lr": 0.1, "momentum": 0.9, "dampening": 0.1, "nesterov": True},
])
def test_invalid_options_rejected(kwargs):
    from nanotorch.optim import SGD

    with pytest.raises(ValueError):
        SGD([Tensor([1.], True)], **kwargs)


def test_invalid_parameters_rejected():
    from nanotorch.optim import SGD

    with pytest.raises(ValueError):
        SGD([], lr=0.1)
    with pytest.raises(TypeError):
        SGD([1], lr=0.1)
