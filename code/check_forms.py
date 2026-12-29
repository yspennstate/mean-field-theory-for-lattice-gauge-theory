"""Theorem on p-forms, checked exactly for Z_2 on small boxes of side 2 (p = 0, 1, 2)."""
from itertools import combinations, product
from math import cosh, log

import numpy as np


def cells(d, p, side=2):
    """p-cells as (position, directions)."""
    out = []
    for dirs in combinations(range(d), p):
        for x in product(*[range(side - 1 if k in dirs else side) for k in range(d)]):
            out.append((x, dirs))
    return out


def value(d, p, c):
    """(d-p) ln Z(c/(d-p)) / (number of (p+1)-cells); Z is the average over all +1/-1 configurations."""
    index = {cell: i for i, cell in enumerate(cells(d, p))}
    states = np.arange(1 << len(index))
    action = np.zeros(len(states), dtype=np.int16)
    top = cells(d, p + 1)
    for x, dirs in top:
        parity = np.zeros(len(states), dtype=np.int64)
        for k in dirs:
            face = tuple(j for j in dirs if j != k)
            for step in (0, 1):
                y = x[:k] + (x[k] + step,) + x[k + 1:]
                parity ^= (states >> index[(y, face)]) & 1
        action += (1 - 2 * parity).astype(np.int16)
    w = c / (d - p) * action
    m = w.max()
    return (d - p) * (m + log(np.exp(w - m).mean())) / len(top)


if __name__ == "__main__":
    for p, dims in ((0, (1, 2, 3, 4)), (1, (2, 3)), (2, (3, 4))):
        for c in (0.5, 2.0, 6.0):
            vals = [value(d, p, c) for d in dims]
            ok = abs(vals[0] - log(cosh(c))) < 1e-10 and all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))
            print("p=%d c=%.1f " % (p, c) + "  ".join("d=%d %.6f" % t for t in zip(dims, vals)),
                  "ok" if ok else "VIOLATED", flush=True)
