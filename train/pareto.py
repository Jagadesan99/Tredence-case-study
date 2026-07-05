import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prune.pruner import Pruner
from train.common import RESULTS, train
from train.data import load_mnist

SPARSITIES = [0.0, 0.5, 0.75, 0.9, 0.95]
CRITERIA = ["saliency", "magnitude"]


def run_one(x_train, y_train, x_test, y_test, sparsity, criterion, regrow,
            seed, epochs, batch):
    steps_per_epoch = int(np.ceil(len(x_train) / batch))

    def factory(model, opt):
        return Pruner(model.weights(), opt, sparsity,
                      begin=steps_per_epoch,
                      end=int(0.7 * steps_per_epoch * epochs),
                      every=max(1, steps_per_epoch // 4),
                      criterion=criterion, regrow=regrow)

    _, pruner, history = train(x_train, y_train, x_test, y_test,
                               seed=seed, epochs=epochs, batch=batch,
                               pruner_factory=factory if sparsity > 0 else None,
                               log=None)
    achieved = pruner.sparsity() if pruner else 0.0
    return achieved, history[-1]["test_acc"]


def main():
    p = argparse.ArgumentParser(description="Part 4: sparsity-accuracy Pareto sweep")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--subset", type=int, default=10000)
    p.add_argument("--regrow", type=float, default=0.1,
                   help="regrowth fraction for the saliency runs (magnitude stays pure)")
    args = p.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for seed in range(args.seeds):
        x_train, y_train, x_test, y_test = load_mnist(args.subset, seed)
        for sparsity in SPARSITIES:
            for criterion in CRITERIA:
                if sparsity == 0.0 and criterion != "saliency":
                    continue  # dense baseline only needs one run per seed
                regrow = args.regrow if criterion == "saliency" else 0.0
                achieved, acc = run_one(x_train, y_train, x_test, y_test,
                                        sparsity, criterion, regrow,
                                        seed, args.epochs, args.batch)
                name = "dense" if sparsity == 0.0 else criterion
                rows.append((name, sparsity, achieved, seed, acc))
                print(f"{name:9s} target {sparsity:.2f}  achieved {achieved:.3f}  "
                      f"seed {seed}  test acc {acc:.4f}")

    csv_path = os.path.join(RESULTS, "pareto.csv")
    with open(csv_path, "w") as f:
        f.write("criterion,target_sparsity,achieved_sparsity,seed,test_acc\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]},{r[4]:.4f}\n")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for criterion, marker in [("saliency", "o"), ("magnitude", "s")]:
        xs, means, stds = [], [], []
        for sparsity in SPARSITIES:
            accs = [r[4] for r in rows
                    if r[1] == sparsity and r[0] in (criterion, "dense")]
            if not accs:
                continue
            xs.append(sparsity)
            means.append(np.mean(accs))
            stds.append(np.std(accs))
        ax.errorbar(xs, means, yerr=stds, marker=marker, capsize=3, label=criterion)
    ax.set_xlabel("target sparsity")
    ax.set_ylabel("test accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "pareto.png"), dpi=120)

    print("\nsummary (mean +/- std over seeds):")
    for criterion in CRITERIA:
        for sparsity in SPARSITIES[1:]:
            accs = [r[4] for r in rows if r[0] == criterion and r[1] == sparsity]
            print(f"  {criterion:9s} {sparsity:.2f}: "
                  f"{np.mean(accs):.4f} +/- {np.std(accs):.4f}")


if __name__ == "__main__":
    main()
