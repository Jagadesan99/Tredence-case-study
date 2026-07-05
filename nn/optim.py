import numpy as np


class _Optimizer:
    """Base class holding the mask logic shared by SGD and Adam.

    Masked entries get their gradient zeroed before entering any state
    update, so momentum/moments for a pruned connection stay exactly zero
    and a later revival starts from a clean slate.
    """

    def __init__(self, params):
        self.params = list(params)
        self.masks = [None] * len(self.params)

    def set_mask(self, param, mask):
        i = next(j for j, p in enumerate(self.params) if p is param)
        self.masks[i] = mask
        self._clear_state(i, mask == 0)
        param.data[mask == 0] = 0.0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def _clear_state(self, i, where):
        raise NotImplementedError


class SGD(_Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.9):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.vel = [np.zeros_like(p.data) for p in self.params]

    def _clear_state(self, i, where):
        self.vel[i][where] = 0.0

    def step(self):
        for p, vel, mask in zip(self.params, self.vel, self.masks):
            g = p.grad if mask is None else p.grad * mask
            vel *= self.momentum
            vel += g
            p.data -= self.lr * vel


class Adam(_Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def _clear_state(self, i, where):
        self.m[i][where] = 0.0
        self.v[i][where] = 0.0

    def step(self):
        self.t += 1
        for p, m, v, mask in zip(self.params, self.m, self.v, self.masks):
            g = p.grad if mask is None else p.grad * mask
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
