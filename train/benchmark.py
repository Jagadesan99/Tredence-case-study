import argparse
import os
import time

import numpy as np

from prune.sparse import SparseMLP
from train.common import RESULTS, SIZES
from train.data import load_mnist


def dense_forward(weights, biases, x):
    for w, b in zip(weights[:-1], biases[:-1]):
        x = np.maximum(x @ w + b, 0.0)
    return x @ weights[-1] + biases[-1]


def time_it(fn, x, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
    return min(times)


def main():
    p = argparse.ArgumentParser(
        description="Part 4: measure the real cost of the pruned model")
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()

    path = os.path.join(RESULTS, "pruned_model.npz")
    if not os.path.exists(path):
        raise SystemExit("no pruned model found - run train.train_prune first")

    d = np.load(path)
    n_layers = len(SIZES) - 1
    weights = [d[f"W{i}"] for i in range(n_layers)]
    biases = [d[f"b{i}"] for i in range(n_layers)]

    _, _, x_test, y_test = load_mnist()
    sparse = SparseMLP(weights, biases)

    dense_logits = dense_forward(weights, biases, x_test)
    sparse_logits = sparse(x_test)
    assert np.allclose(dense_logits, sparse_logits), "sparse forward disagrees with dense"
    sparse_pred = sparse_logits.argmax(axis=1)

    total = sum(w.size for w in weights)
    active = sum(np.count_nonzero(w) for w in weights)
    dense_flops = sum(2 * w.size for w in weights)
    sparse_flops = sparse.flops_per_example()

    t_dense = time_it(lambda x: dense_forward(weights, biases, x), x_test, args.repeats)
    t_sparse = time_it(sparse, x_test, args.repeats)

    acc = (sparse_pred == y_test).mean()
    print(f"test accuracy:        {acc:.4f}")
    print(f"weights:              {active} active / {total} total "
          f"({1 - active / total:.1%} sparse)")
    print(f"flops per example:    {sparse_flops} sparse vs {dense_flops} dense "
          f"({dense_flops / sparse_flops:.1f}x fewer)")
    print(f"forward pass (10k):   {t_sparse * 1e3:.1f} ms sparse vs "
          f"{t_dense * 1e3:.1f} ms dense")
    if t_sparse > t_dense:
        print("note: the sparse path does less arithmetic but loses on wall-clock "
              "here because the dense path is a single BLAS call; see DESIGN.md")


if __name__ == "__main__":
    main()
