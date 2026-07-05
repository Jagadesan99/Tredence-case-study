import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train.common import RESULTS, save_history, train
from train.data import load_mnist


def main():
    p = argparse.ArgumentParser(description="Part 2: dense MLP on MNIST")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subset", type=int, default=None,
                   help="train on a random subset of this size")
    args = p.parse_args()

    x_train, y_train, x_test, y_test = load_mnist(args.subset, args.seed)
    _, _, history = train(x_train, y_train, x_test, y_test,
                          seed=args.seed, epochs=args.epochs,
                          lr=args.lr, batch=args.batch)

    os.makedirs(RESULTS, exist_ok=True)
    save_history(history, os.path.join(RESULTS, "dense_history.csv"))

    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [h["loss"] for h in history])
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax2.plot(epochs, [h["test_acc"] for h in history], label="test")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "dense_learning_curve.png"), dpi=120)
    print(f"final test accuracy: {history[-1]['test_acc']:.4f}")


if __name__ == "__main__":
    main()
