import numpy as np


class SparseLinear:
    """Column-compressed layer: for each output unit we store only the
    indices and values of its surviving input connections, and the forward
    pass only does that work. Nothing here multiplies by zero."""

    def __init__(self, W, b):
        self.cols = []
        self.nnz = 0
        for j in range(W.shape[1]):
            idx = np.flatnonzero(W[:, j])
            self.cols.append((idx, W[idx, j].copy()))
            self.nnz += idx.size
        self.b = b.copy()

    def __call__(self, x):
        out = np.empty((x.shape[0], len(self.cols)))
        for j, (idx, vals) in enumerate(self.cols):
            out[:, j] = x[:, idx] @ vals + self.b[j]
        return out


class SparseMLP:
    def __init__(self, weights, biases):
        self.layers = [SparseLinear(w, b) for w, b in zip(weights, biases)]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = np.maximum(layer(x), 0.0)
        return self.layers[-1](x)

    def flops_per_example(self):
        # multiply + add per stored connection
        return sum(2 * layer.nnz for layer in self.layers)
