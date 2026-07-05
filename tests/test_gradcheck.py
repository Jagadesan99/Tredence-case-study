import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy
from nn.layers import MLP

rng = np.random.default_rng(42)


def numerical_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        f_plus = f()
        x[i] = old - eps
        f_minus = f()
        x[i] = old
        g[i] = (f_plus - f_minus) / (2 * eps)
    return g


def check(make_loss, *tensors, tol=1e-6):
    loss = make_loss()
    loss.backward()
    for t in tensors:
        num = numerical_grad(lambda: make_loss().data.item(), t.data)
        assert np.allclose(t.grad, num, atol=tol), \
            f"analytic\n{t.grad}\nvs numerical\n{num}"


def test_add():
    a = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    b = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    check(lambda: ((a + b) * (a + b)).sum(), a, b)


def test_add_broadcast():
    # the (N, D) + (D,) case called out in the assignment
    a = Tensor(rng.normal(size=(5, 3)), requires_grad=True)
    b = Tensor(rng.normal(size=(3,)), requires_grad=True)
    check(lambda: ((a + b) * (a + b)).sum(), a, b)


def test_sub():
    a = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    b = Tensor(rng.normal(size=(3,)), requires_grad=True)
    check(lambda: ((a - b) * (a - b)).sum(), a, b)


def test_mul_broadcast():
    a = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    b = Tensor(rng.normal(size=(3,)), requires_grad=True)
    check(lambda: (a * b).sum(), a, b)


def test_div():
    a = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    b = Tensor(rng.normal(size=(3,)) + 3.0, requires_grad=True)  # keep away from 0
    check(lambda: (a / b).sum(), a, b)


def test_matmul():
    a = Tensor(rng.normal(size=(4, 5)), requires_grad=True)
    b = Tensor(rng.normal(size=(5, 3)), requires_grad=True)
    check(lambda: (a @ b).sum(), a, b)


def test_sum_axis():
    a = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    check(lambda: (a.sum(axis=0) * a.sum(axis=0)).sum(), a)


def test_mean():
    a = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    check(lambda: (a * a).mean(), a)


def test_relu():
    # offset so no element sits at the kink, where finite differences lie
    data = rng.normal(size=(4, 3))
    data[np.abs(data) < 0.1] += 0.2
    a = Tensor(data, requires_grad=True)
    check(lambda: (a.relu() * a.relu()).sum(), a)


def test_tanh():
    a = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    check(lambda: a.tanh().sum(), a)


def test_softmax_cross_entropy():
    logits = Tensor(rng.normal(size=(6, 4)), requires_grad=True)
    labels = rng.integers(0, 4, size=6)
    check(lambda: softmax_cross_entropy(logits, labels), logits)


def test_softmax_stability():
    # huge logits must not overflow
    logits = Tensor(np.array([[1000.0, 0.0, -1000.0]]), requires_grad=True)
    loss = softmax_cross_entropy(logits, np.array([0]))
    assert np.isfinite(loss.data)
    loss.backward()
    assert np.isfinite(logits.grad).all()


def test_gradient_accumulation():
    # a tensor used twice must receive the sum of both contributions
    a = Tensor(rng.normal(size=(3,)), requires_grad=True)
    check(lambda: (a * a + a * 2.0).sum(), a)


def test_whole_mlp():
    model = MLP([5, 8, 3], np.random.default_rng(0))
    x = rng.normal(size=(4, 5))
    labels = rng.integers(0, 3, size=4)

    def loss():
        return softmax_cross_entropy(model(Tensor(x)), labels)

    check(loss, *model.parameters(), tol=1e-5)
