"""The Part 1 correctness requirement: masked weights must contribute zero
to the forward pass, get a well-defined gradient, and never have their
optimizer state corrupt training after a prune or a revival."""

import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy
from nn.layers import MLP
from nn.optim import Adam, SGD

rng = np.random.default_rng(7)


def make_problem():
    model = MLP([6, 8, 3], np.random.default_rng(1))
    x = rng.normal(size=(16, 6))
    y = rng.integers(0, 3, size=16)
    return model, x, y


def loss_and_grads(model, x, y):
    loss = softmax_cross_entropy(model(Tensor(x)), y)
    loss.backward()
    return loss


def test_masked_weight_contributes_zero():
    model, x, y = make_problem()
    w = model.layers[0].W
    mask = (rng.random(w.data.shape) > 0.5).astype(float)

    w.data *= mask
    out_masked = model(Tensor(x)).data.copy()

    # changing a masked entry and re-applying the mask must not change anything
    w.data[mask == 0] = 99.0
    w.data *= mask
    assert np.array_equal(model(Tensor(x)).data, out_masked)


def test_masked_weight_gradient_is_true_gradient_at_zero():
    # dL/dw at w=0 must be finite and match finite differences: it tells us
    # how much the loss would move if the connection came back, which is
    # exactly the signal regrowth needs
    model, x, y = make_problem()
    w = model.layers[0].W
    i, j = 2, 3
    w.data[i, j] = 0.0

    model_loss = loss_and_grads(model, x, y)
    analytic = w.grad[i, j]
    assert np.isfinite(analytic)

    eps = 1e-6
    w.data[i, j] = eps
    up = softmax_cross_entropy(model(Tensor(x)), y).data.item()
    w.data[i, j] = -eps
    down = softmax_cross_entropy(model(Tensor(x)), y).data.item()
    w.data[i, j] = 0.0
    assert np.isclose(analytic, (up - down) / (2 * eps), atol=1e-6)


def _run_steps(model, opt, x, y, n):
    for _ in range(n):
        opt.zero_grad()
        loss_and_grads(model, x, y)
        opt.step()


def test_optimizer_keeps_masked_weights_at_exact_zero():
    for opt_cls in (Adam, SGD):
        model, x, y = make_problem()
        opt = opt_cls(model.parameters())
        w = model.layers[0].W
        mask = (rng.random(w.data.shape) > 0.5).astype(float)
        opt.set_mask(w, mask)

        _run_steps(model, opt, x, y, 25)
        assert (w.data[mask == 0] == 0.0).all()


def test_adam_moments_stay_zero_for_masked_weights():
    model, x, y = make_problem()
    opt = Adam(model.parameters())
    w = model.layers[0].W
    mask = np.ones_like(w.data)
    mask[0, :] = 0.0

    # build up moments first, then prune
    _run_steps(model, opt, x, y, 10)
    opt.set_mask(w, mask)
    _run_steps(model, opt, x, y, 10)

    i = model.parameters().index(w)
    assert (opt.m[i][0, :] == 0.0).all()
    assert (opt.v[i][0, :] == 0.0).all()


def test_revived_weight_gets_fresh_moments():
    # prune a connection, train, revive it: its first update must look like
    # Adam starting from zero moments, not like the stale pre-prune momentum
    model, x, y = make_problem()
    opt = Adam(model.parameters())
    w = model.layers[0].W
    i, j = 1, 4

    _run_steps(model, opt, x, y, 10)  # accumulate real moments

    mask = np.ones_like(w.data)
    mask[i, j] = 0.0
    opt.set_mask(w, mask)
    _run_steps(model, opt, x, y, 10)

    mask[i, j] = 1.0
    opt.set_mask(w, mask)

    opt.zero_grad()
    loss_and_grads(model, x, y)
    g = w.grad[i, j]
    before = w.data[i, j]
    assert before == 0.0
    opt.step()

    # reproduce what one Adam step from zeroed moments would do
    t = opt.t
    m = (1 - opt.b1) * g / (1 - opt.b1 ** t)
    v = (1 - opt.b2) * g * g / (1 - opt.b2 ** t)
    expected = before - opt.lr * m / (np.sqrt(v) + opt.eps)
    assert np.isclose(w.data[i, j], expected)
