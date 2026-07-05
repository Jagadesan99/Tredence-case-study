# Self-pruning MLP from scratch

A small reverse-mode autodiff engine written in pure NumPy, used to train an
MLP on MNIST that prunes its own least-useful connections during training
under a hard sparsity budget.

**Dependency note:** scikit-learn is used *only* to download MNIST via
`fetch_openml` (it is cached locally after the first run). No sklearn code
touches training, models or gradients. The autodiff engine, layers, Adam,
pruning and training loop are all in this repo.

## Layout

```
engine/   Tensor + reverse-mode autodiff
nn/       Linear/MLP layers, SGD-momentum and Adam (mask-aware)
prune/    importance criteria, cubic schedule, regrowth, sparse forward pass
train/    data loading, training scripts, Pareto sweep, cost benchmark
tests/    gradient checks, masked-weight correctness, pruner behaviour
results/  committed plots and raw numbers
```

## Setup

Python 3.10+. With uv:

```
uv sync
```

(or `pip install numpy scikit-learn matplotlib pytest` into a venv.)

The first command that needs data downloads MNIST (~130 MB, one time).

## Commands

Gradient-check and masking tests:

```
uv run pytest
```

Part 2 — dense training (10 epochs, full MNIST):

```
uv run python -m train.train_dense
```

Part 3 — self-pruning run to 90% sparsity:

```
uv run python -m train.train_prune --sparsity 0.9
```

Part 4 — Pareto sweep (0/50/75/90/95% sparsity, saliency vs magnitude,
3 seeds, on a fixed 10k train subset so it finishes in reasonable time):

```
uv run python -m train.pareto
```

Part 4 — real cost measurement on the model saved by the Part 3 run:

```
uv run python -m train.benchmark
```

Plots and CSVs land in `results/`. All scripts take `--seed` (default 0) and
the defaults reproduce the committed numbers.

## What the pruning does

- **Criterion:** mean of `(w * dL/dw)^2` over recent batches — a first-order
  Taylor estimate of how much the loss moves if the connection is zeroed.
  `--criterion magnitude` gives the `|w|` baseline for comparison.
- **Schedule:** cubic sparsity ramp (Zhu & Gupta) between epoch 1 and 70% of
  training, then fixed-topology fine-tuning.
- **Regrowth:** at each pruning event a decaying fraction of connections can
  come back if their accumulated gradient says they matter (`--regrow`,
  default 0.1). Revived weights restart at zero with fresh optimizer state.
- **Honest masking:** pruned weights are real zeros in the weight array, the
  optimizer never updates them, and their Adam moments are cleared. During
  *training* the forward pass is still a dense matmul over those zeros — the
  usual shortcut, and it is not a speedup, which is why `train.benchmark`
  measures a separate sparse forward path that only touches surviving
  connections (see DESIGN.md for the honest wall-clock discussion).

Initialization: He (`std = sqrt(2/fan_in)`) because the hidden layers are
ReLU; it keeps pre-activation variance roughly constant with depth so
training starts stable. Biases start at zero. The training loop asserts the
loss stays finite every epoch.
