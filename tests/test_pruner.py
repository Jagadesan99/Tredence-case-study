import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy
from nn.layers import MLP
from nn.optim import Adam
from prune.pruner import Pruner, cubic_sparsity

rng = np.random.default_rng(3)


def test_cubic_schedule():
    assert cubic_sparsity(0, 0.9, 10, 100) == 0.0
    assert cubic_sparsity(100, 0.9, 10, 100) == 0.9
    assert cubic_sparsity(500, 0.9, 10, 100) == 0.9
    vals = [cubic_sparsity(s, 0.9, 10, 100) for s in range(10, 101)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    # most of the pruning should happen early
    assert cubic_sparsity(55, 0.9, 10, 100) > 0.75


def _train_with_pruner(criterion, regrow, steps=60):
    model = MLP([6, 16, 3], np.random.default_rng(0))
    opt = Adam(model.parameters())
    pruner = Pruner(model.weights(), opt, final_sparsity=0.8,
                    begin=5, end=50, every=5,
                    criterion=criterion, regrow=regrow)
    x = rng.normal(size=(32, 6))
    y = rng.integers(0, 3, size=32)
    for step in range(steps):
        opt.zero_grad()
        loss = softmax_cross_entropy(model(Tensor(x)), y)
        loss.backward()
        pruner.observe()
        opt.step()
        pruner.step(step)
    return model, pruner


def test_hits_target_sparsity_exactly():
    for criterion in ("saliency", "magnitude"):
        _, pruner = _train_with_pruner(criterion, regrow=0.0)
        total = sum(m.size for m in pruner.masks)
        assert abs(pruner.sparsity() - 0.8) < 1.0 / total + 1e-9


def test_masked_weights_are_real_zeros():
    model, pruner = _train_with_pruner("saliency", regrow=0.0)
    for w, mask in zip(model.weights(), pruner.masks):
        assert (w.data[mask == 0] == 0.0).all()


def test_regrowth_respects_budget():
    _, pruner = _train_with_pruner("saliency", regrow=0.3)
    total = sum(m.size for m in pruner.masks)
    assert abs(pruner.sparsity() - 0.8) < 1.0 / total + 1e-9
