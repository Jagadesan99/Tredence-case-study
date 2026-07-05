import numpy as np

from prune.sparse import SparseMLP

rng = np.random.default_rng(11)


def test_sparse_forward_matches_dense():
    sizes = [10, 20, 5]
    weights, biases = [], []
    for a, b in zip(sizes, sizes[1:]):
        w = rng.normal(size=(a, b))
        w[rng.random(w.shape) < 0.9] = 0.0
        weights.append(w)
        biases.append(rng.normal(size=b))

    x = rng.normal(size=(7, 10))
    dense = np.maximum(x @ weights[0] + biases[0], 0.0) @ weights[1] + biases[1]

    sparse = SparseMLP(weights, biases)
    assert np.allclose(sparse(x), dense)


def test_flop_count():
    w = rng.normal(size=(10, 4))
    w[rng.random(w.shape) < 0.5] = 0.0
    sparse = SparseMLP([w], [np.zeros(4)])
    assert sparse.flops_per_example() == 2 * np.count_nonzero(w)
