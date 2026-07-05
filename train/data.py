import os

import numpy as np

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "mnist.npz")


def load_mnist(subset=None, seed=0):
    """Returns (x_train, y_train, x_test, y_test), pixels scaled to [0, 1].

    Uses sklearn's fetch_openml purely to download the dataset (the one
    permitted use), then caches it locally as an npz so later runs are fast.
    """
    if not os.path.exists(CACHE):
        from sklearn.datasets import fetch_openml
        print("downloading MNIST (first run only)...")
        x, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.savez_compressed(CACHE, x=x.astype(np.float32), y=y.astype(np.int64))

    d = np.load(CACHE)
    x, y = d["x"] / 255.0, d["y"]
    x_train, y_train = x[:60000], y[:60000]
    x_test, y_test = x[60000:], y[60000:]

    if subset is not None and subset < len(x_train):
        idx = np.random.default_rng(seed).permutation(len(x_train))[:subset]
        x_train, y_train = x_train[idx], y_train[idx]

    return x_train, y_train, x_test, y_test
