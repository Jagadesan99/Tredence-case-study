import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prune.pruner import Pruner
from train.common import RESULTS, save_history, train
from train.data import load_mnist


def make_pruner_factory(args, steps_per_epoch, total_steps):
    # warm up for one epoch, prune over the middle of training, then let the
    # fixed topology fine-tune for the rest
    begin = steps_per_epoch
    end = int(0.7 * total_steps)
    every = max(1, steps_per_epoch // 4)

    def factory(model, opt):
        return Pruner(model.weights(), opt, args.sparsity, begin, end,
                      every=every, criterion=args.criterion, regrow=args.regrow)

    return factory


def main():
    p = argparse.ArgumentParser(description="Part 3: self-pruning MLP on MNIST")
    p.add_argument("--sparsity", type=float, default=0.9)
    p.add_argument("--criterion", choices=["saliency", "magnitude"], default="saliency")
    p.add_argument("--regrow", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subset", type=int, default=None)
    args = p.parse_args()

    x_train, y_train, x_test, y_test = load_mnist(args.subset, args.seed)
    steps_per_epoch = int(np.ceil(len(x_train) / args.batch))
    factory = make_pruner_factory(args, steps_per_epoch, steps_per_epoch * args.epochs)

    model, pruner, history = train(x_train, y_train, x_test, y_test,
                                   seed=args.seed, epochs=args.epochs,
                                   lr=args.lr, batch=args.batch,
                                   pruner_factory=factory)

    os.makedirs(RESULTS, exist_ok=True)
    save_history(history, os.path.join(RESULTS, "prune_history.csv"))

    weights = {f"W{i}": layer.W.data for i, layer in enumerate(model.layers)}
    biases = {f"b{i}": layer.b.data for i, layer in enumerate(model.layers)}
    np.savez(os.path.join(RESULTS, "pruned_model.npz"), **weights, **biases)

    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [h["loss"] for h in history])
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2.plot(epochs, [h["test_acc"] for h in history], label="test acc")
    ax2.plot(epochs, [h["sparsity"] for h in history], label="sparsity")
    ax2.set_xlabel("epoch")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "prune_run.png"), dpi=120)

    print(f"final sparsity: {pruner.sparsity():.4f}")
    print(f"final test accuracy: {history[-1]['test_acc']:.4f}")


if __name__ == "__main__":
    main()
