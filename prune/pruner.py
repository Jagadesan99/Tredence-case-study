import numpy as np


def cubic_sparsity(step, final, begin, end):
    """Zhu & Gupta ramp: fast pruning early while the net can still recover,
    slowing down as it approaches the target."""
    if step < begin:
        return 0.0
    if step >= end:
        return final
    f = (step - begin) / (end - begin)
    return final * (1.0 - (1.0 - f) ** 3)


class Pruner:
    """Gradually masks out the least important weights during training.

    criterion:
      "saliency"  - mean of (w * dL/dw)^2 over the batches since the last
                    pruning event (first-order Taylor estimate of the loss
                    change from zeroing w)
      "magnitude" - w^2, the classic baseline

    If regrow > 0, each pruning event may also swap connections back in:
    masked weights with the largest accumulated gradient are revived (at
    zero) in place of the weakest survivors, RigL-style. The swap fraction
    decays linearly to zero over the pruning window so the topology settles.
    """

    def __init__(self, weights, optimizer, final_sparsity, begin, end,
                 every=100, criterion="saliency", regrow=0.0):
        self.weights = list(weights)
        self.opt = optimizer
        self.final = final_sparsity
        self.begin = begin
        self.end = end
        self.every = every
        self.criterion = criterion
        self.regrow = regrow
        self.masks = [np.ones_like(w.data) for w in self.weights]
        self._reset_stats()

    def _reset_stats(self):
        self._wg2 = [np.zeros_like(w.data) for w in self.weights]
        self._g2 = [np.zeros_like(w.data) for w in self.weights]
        self._n = 0

    def observe(self):
        # call after backward(), before optimizer.step()
        for i, w in enumerate(self.weights):
            self._wg2[i] += (w.data * w.grad) ** 2
            self._g2[i] += w.grad ** 2
        self._n += 1

    def sparsity(self):
        masked = sum((m == 0).sum() for m in self.masks)
        total = sum(m.size for m in self.masks)
        return masked / total

    def step(self, step_no):
        if not (self.begin <= step_no <= self.end):
            return
        # always fire at the window end so the final target is hit exactly
        if step_no != self.end and (step_no - self.begin) % self.every != 0:
            return
        target = cubic_sparsity(step_no, self.final, self.begin, self.end)
        self._prune_to(target, step_no)
        self._reset_stats()

    def _prune_to(self, target, step_no):
        if self.criterion == "saliency":
            scores = [wg2 / max(self._n, 1) for wg2 in self._wg2]
        else:
            scores = [w.data ** 2 for w in self.weights]

        flat_score = np.concatenate([s.ravel() for s in scores])
        flat_mask = np.concatenate([m.ravel() for m in self.masks])
        total = flat_score.size
        n_keep = total - int(round(target * total))

        active = np.flatnonzero(flat_mask)
        keep = active[np.argsort(flat_score[active])[-n_keep:]]

        if self.regrow > 0:
            frac = self.regrow * (1.0 - (step_no - self.begin) / (self.end - self.begin))
            k = int(frac * n_keep)
            pool = np.flatnonzero(flat_mask == 0)
            k = min(k, pool.size)
            if k > 0:
                flat_g2 = np.concatenate([g.ravel() for g in self._g2])
                revive = pool[np.argsort(flat_g2[pool])[-k:]]
                # keep is sorted ascending by score, so the weakest come first
                keep = np.concatenate([keep[k:], revive])

        new_flat = np.zeros(total)
        new_flat[keep] = 1.0

        offset = 0
        for i, w in enumerate(self.weights):
            n = w.data.size
            self.masks[i] = new_flat[offset:offset + n].reshape(w.data.shape)
            self.opt.set_mask(w, self.masks[i])
            offset += n
