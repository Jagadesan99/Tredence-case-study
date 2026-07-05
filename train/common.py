import os

import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy
from nn.layers import MLP
from nn.optim import Adam

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")

SIZES = [784, 256, 128, 10]


def accuracy(model, x, y, batch=1000):
    correct = 0
    for i in range(0, len(x), batch):
        logits = model(Tensor(x[i:i + batch]))
        correct += (logits.data.argmax(axis=1) == y[i:i + batch]).sum()
    return correct / len(x)


def train(x_train, y_train, x_test, y_test, seed, epochs, lr=1e-3,
          batch=128, pruner_factory=None, log=print):
    """Shared loop for the dense and pruning runs. Returns the model,
    pruner (or None) and per-epoch history."""
    rng = np.random.default_rng(seed)
    model = MLP(SIZES, rng)
    opt = Adam(model.parameters(), lr=lr)
    pruner = pruner_factory(model, opt) if pruner_factory else None

    history = []
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x_train))
        losses = []
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            logits = model(Tensor(x_train[idx]))
            loss = softmax_cross_entropy(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            if pruner:
                pruner.observe()
            opt.step()
            if pruner:
                pruner.step(step)
            losses.append(loss.data.item())
            step += 1

        rec = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "train_acc": accuracy(model, x_train, y_train),
            "test_acc": accuracy(model, x_test, y_test),
            "sparsity": pruner.sparsity() if pruner else 0.0,
        }
        history.append(rec)
        if log:
            log(f"epoch {rec['epoch']:2d}  loss {rec['loss']:.4f}  "
                f"train {rec['train_acc']:.4f}  test {rec['test_acc']:.4f}"
                + (f"  sparsity {rec['sparsity']:.3f}" if pruner else ""))
        assert np.isfinite(rec["loss"]), "loss went non-finite"

    return model, pruner, history


def save_history(history, path):
    keys = list(history[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for rec in history:
            f.write(",".join(str(rec[k]) for k in keys) + "\n")
