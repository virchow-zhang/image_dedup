"""Require agreement in several textured blocks, not just a white background."""

import numpy as np


def distributed_match(a, b, clipped=False):
    def tiles(x):
        h, w = (n // 4 for n in x.shape)
        t = x[: 4 * h, : 4 * w].astype(np.float32).reshape(4, h, 4, w)
        t = t.transpose(0, 2, 1, 3).reshape(16, -1)
        return t - t.mean(axis=1, keepdims=True)

    x, y = tiles(a), tiles(b)
    informative = np.maximum(x.std(1), y.std(1)) >= 6
    if clipped:
        informative = np.minimum(x.std(1), y.std(1)) >= 10
    if informative.sum() < 6:
        return False
    corr = (x * y).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1)
    return np.mean(corr[informative] >= 0.90) >= 0.8
