# Design notes

## 1. The importance criterion, derived

I want a score that approximates "how much does the loss go up if I zero
connection i". Taylor-expand the loss around the current weights, with the
perturbation being `dw_i = 0 - w_i = -w_i` on that single coordinate:

```
L(w with w_i = 0) - L(w) = g_i * (-w_i) + 1/2 * H_ii * w_i^2 + ...
```

So to first order, the loss change from removing connection i is `-g_i w_i`,
and its size is `|w_i * g_i|`. That is the saliency.

Two practical fixes on top of the raw formula:

- Near convergence `E[g_i] -> 0` for every weight, so a single-batch saliency
  is mostly noise. I accumulate `(w_i * g_i)^2` over all mini-batches since
  the last pruning event and use the mean. Squaring before averaging keeps
  the variance of the per-batch loss sensitivity in the score rather than
  letting positive and negative contributions cancel, which is what you want:
  a weight whose removal swings the loss around on different batches is not
  safe to remove even if the swings average out.
- Scores are compared globally across layers, not per layer, so layers earn
  their share of the budget (the first 784x256 layer ends up much sparser
  than the small output layer, which is the right outcome).

Why this beats magnitude: `|w|` is the special case where you assume every
weight sits on an equally sensitive path. It misses small weights on
high-gradient paths (removing them hurts) and wastes budget keeping large
weights whose downstream path is dead (removing them is free). Magnitude is
still a decent baseline precisely because `|w * g|` contains `|w|` as a
factor — which is why the comparison in Part 4 needs multiple seeds to show
the gap is real and not noise.

Regrowth uses a different score, because a masked weight has `w_i = 0` and
therefore zero saliency by construction. For those, the first-order term of
*adding* the connection back is proportional to `|g_i|` at `w_i = 0`, so I
accumulate `g_i^2` and revive the masked connections with the largest value
(this is essentially RigL's grow criterion). The swap fraction decays
linearly to zero over the pruning window so the topology settles and the
final fine-tuning phase trains a fixed architecture — constantly churning
connections late in training would keep injecting fresh zero-weight
parameters that never get time to train.

## 2. The gradient of a masked weight

The engine computes the true `dL/dw_i` evaluated at `w_i = 0` — masked
weights are not special-cased anywhere in the autodiff. The loss is a smooth
function of every weight, so this gradient is perfectly well-defined; a mask
is a statement about which weights we *allow to move*, not a change to the
function being differentiated.

Keeping the true gradient is a deliberate choice: it answers "what would
this connection do if it came back", which is exactly the signal regrowth
needs. Zeroing the gradient inside the engine would destroy that
information for no benefit.

The constraint is enforced in the optimizer instead, and this is where quick
implementations go wrong. Three things have to hold:

1. The update for a masked weight must be exactly zero, so the stored weight
   stays a true 0.0 (honest masking, not near-zero drift).
2. The optimizer *state* must not keep integrating gradients for a frozen
   weight. If Adam's `m` and `v` keep accumulating while the weight is
   frozen, a later revival applies a large first step in a stale direction —
   the "silent corruption" the assignment warns about. My optimizers mask
   the gradient *before* it enters the momentum/moment updates, so state for
   pruned weights stays exactly zero.
3. On the pruning event itself, existing state for newly-masked weights is
   cleared (`set_mask`), so a revived connection always starts from zero
   weight and zero moments — indistinguishable from a freshly initialized
   parameter as far as Adam is concerned.

`tests/test_masking.py::test_revived_weight_gets_fresh_moments` checks point
3 end-to-end: build up moments, prune, train, revive, and assert the next
update equals a from-scratch Adam step.

## 3. Where the engine bottlenecks

For this MLP the flops live in the Linear layers: one matmul forward, two in
backward (`dX = dY @ W.T`, `dW = X.T @ dY`). Those already go through BLAS
via NumPy, so the engine's own overhead is everything around them:

- Python-level dispatch: every op builds a Tensor, a closure, and tuple of
  parents; the topological sort walks the graph every step. For small
  batches this overhead is comparable to the math.
- Allocation churn: each op allocates fresh output and gradient arrays;
  `_accumulate` allocates zero buffers. No reuse between steps even though
  the graph shape is identical every iteration.
- float64 everywhere. It made gradient checking clean, but it halves
  effective memory bandwidth and BLAS throughput versus float32.

In order of payoff: switch to float32 for training (keep float64 for the
gradcheck suite); since the graph is static across steps, record it once and
replay with preallocated buffers instead of rebuilding closures (this is
most of the gap to a "real" framework); fuse Linear+ReLU forward/backward to
cut intermediate allocations; and for genuinely sparse inference, move the
CSR-style kernel out of Python — the per-column Python loop in
`prune/sparse.py` does 10x less arithmetic at 90% sparsity but loses on
wall-clock to one dense BLAS call at these layer sizes, because loop and
fancy-indexing overhead dominates. That's reported honestly by
`train.benchmark`: the flop and active-parameter reductions are real and
committed; the wall-clock win needs a compiled sparse kernel or structured
sparsity.

## 4. Serving a self-pruned model in a multi-tenant inference service

The first honest admission: unstructured 90% sparsity does not
automatically make serving cheaper. What it reliably buys is memory —
weights stored as CSR at 90% sparsity are ~5x smaller even after paying for
indices — and memory is often the binding constraint in multi-tenant
serving, because it caps how many tenant models a node can hold resident.

So the plan:

- **Freeze and convert at deploy time.** Training artifacts are dense arrays
  with zeros; the serving artifact is CSR (or a blocked sparse format) built
  once, validated bit-for-bit against the dense forward (the same check
  `train.benchmark` does), and content-hashed for cache keys.
- **Pack tenants by memory, not QPS.** Smaller resident models mean more
  tenants per node and fewer cold loads. Memory-map the weight files so the
  OS shares pages across worker processes.
- **Get the compute win from structure, not scattered zeros.** If latency is
  the target, prune with structure — whole neurons, or N:M blocks — so the
  sparse matmul maps onto real hardware kernels (cuSPARSE, sparse tensor
  cores, or just a *smaller dense* matmul when whole units are removed. The
  neuron-level case is the best one: rows/columns that are entirely pruned
  can be physically deleted, and the Pareto sweep tells you how much
  accuracy each sparsity level costs so a per-tenant latency budget can be
  turned into a sparsity choice.
- **Batch within a tenant, isolate across tenants.** Requests for the same
  model batch together; per-tenant concurrency limits stop one tenant's
  traffic from evicting everyone else's weights from cache.
- **Ship the evidence with the model.** Each artifact carries its achieved
  sparsity, eval accuracy, and the seed/config that produced it, so a
  regression in the sparsity-accuracy trade-off is caught at deploy, not by
  a customer.
