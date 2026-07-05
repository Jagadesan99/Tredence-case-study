import numpy as np

from engine.tensor import Tensor


class Linear:
    def __init__(self, n_in, n_out, rng):
        # He init: keeps activation variance roughly constant through ReLU layers
        w = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        self.W = Tensor(w, requires_grad=True)
        self.b = Tensor(np.zeros(n_out), requires_grad=True)

    def __call__(self, x):
        return x @ self.W + self.b


class MLP:
    def __init__(self, sizes, rng):
        self.layers = [Linear(a, b, rng) for a, b in zip(sizes, sizes[1:])]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        return self.layers[-1](x)

    def parameters(self):
        return [p for layer in self.layers for p in (layer.W, layer.b)]

    def weights(self):
        return [layer.W for layer in self.layers]
