"""
lap.py -- local shim that replaces the blocked lap C extension.
Implements lapjv() using scipy.optimize.linear_sum_assignment so
Ultralytics ByteTrack/BotSort keep working without the native DLL.
Placed in the project root so it's found first on sys.path.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment as _lsa

__version__ = "0.5.12-shim"


def lapjv(cost_matrix: np.ndarray, extend_cost: bool = False,
          cost_limit: float = np.inf, return_cost: bool = True):
    """
    Drop-in for lap.lapjv used by Ultralytics trackers.

    Returns (cost, x, y) where:
      x[i] = column assigned to row i  (-1 if unassigned)
      y[j] = row assigned to column j  (-1 if unassigned)
    """
    cm = np.asarray(cost_matrix, dtype=np.float64)
    n, m = cm.shape

    if extend_cost or cost_limit < np.inf:
        # Mask entries above cost_limit so they are never chosen
        masked = np.where(cm > cost_limit, cost_limit + 1e9, cm)
    else:
        masked = cm

    # Pad to square if needed
    size = max(n, m)
    padded = np.full((size, size), cost_limit + 1e9, dtype=np.float64)
    padded[:n, :m] = masked

    row_ind, col_ind = _lsa(padded)

    x = np.full(n, -1, dtype=np.int32)
    y = np.full(m, -1, dtype=np.int32)

    for r, c in zip(row_ind, col_ind):
        if r < n and c < m and cm[r, c] <= cost_limit:
            x[r] = c
            y[c] = r

    if return_cost:
        cost = sum(cm[r, x[r]] for r in range(n) if x[r] >= 0)
        return cost, x, y
    return x, y
