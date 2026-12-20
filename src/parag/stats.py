"""Small statistics helpers."""
import numpy as np


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap confidence interval of the mean."""
    x = np.asarray(x, dtype=float)
    b = np.random.RandomState(seed).choice(x, (n_boot, len(x))).mean(axis=1)
    return tuple(np.percentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
