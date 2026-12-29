"""Exact checks of q_d(c) = (d-1) ln Z_d(c/(d-1)) / P_d, nonincreasing in d, on small boxes.

Z is the Haar average of exp(beta sum_p phi(U_p)), free boundary. Groups Z_2 and Z_3, phi = cos.
Variables are integrated out one at a time (bucket elimination), so there is no sampling.
"""
from itertools import product
from math import cos, pi, log

import numpy as np


def box(shape):
    """Links and plaquettes of a box with the given numbers of sites per direction."""
    d = len(shape)
    links, plaquettes = {}, []
    for x in product(*[range(n) for n in shape]):
        for k in range(d):
            if x[k] + 1 < shape[k]:
                links[(x, k)] = len(links)

    def step(x, k):
        return x[:k] + (x[k] + 1,) + x[k + 1:]

    for x in product(*[range(n) for n in shape]):
        for i in range(d):
            for j in range(i + 1, d):
                if x[i] + 1 < shape[i] and x[j] + 1 < shape[j]:
                    plaquettes.append(((links[(x, i)], 1), (links[(step(x, i), j)], 1),
                                       (links[(step(x, j), i)], -1), (links[(x, j)], -1)))
    return len(links), plaquettes


def log_z(shape, beta, q):
    nlinks, plaquettes = box(shape)
    factors = []
    for p in plaquettes:
        names = [l for l, _ in p]
        table = np.zeros((q,) * 4)
        for values in product(range(q), repeat=4):
            total = sum(s * v for (_, s), v in zip(p, values))
            table[values] = np.exp(beta * cos(2 * pi * total / q))
        factors.append((names, table))
    remaining = set(range(nlinks))
    total = 0.0
    while remaining:
        # sum out the link whose combined factor is smallest
        def size(l):
            return len(set().union(*[set(n) for n, _ in factors if l in n] or [set()]))

        link = min(sorted(remaining), key=size)
        involved = [f for f in factors if link in f[0]]
        factors = [f for f in factors if link not in f[0]]
        remaining.remove(link)
        if not involved:
            continue
        names = sorted(set().union(*[set(n) for n, _ in involved]))
        if q ** len(names) > 2 ** 24:
            raise MemoryError("width %d" % len(names))
        letters = {n: chr(65 + i) if i < 26 else chr(97 + i - 26) for i, n in enumerate(names)}
        spec = ",".join("".join(letters[n] for n in f[0]) for f in involved)
        out = [n for n in names if n != link]
        table = np.einsum(spec + "->" + "".join(letters[n] for n in out), *[f[1] for f in involved],
                          optimize=True) / q
        scale = table.max()
        total += log(scale)
        factors.append((out, table / scale))
    for names, table in factors:
        total += log(float(table))
    return total, len(plaquettes)


def q_value(shape, c, q):
    d = len(shape)
    value, p = log_z(shape, c / (d - 1), q)
    return (d - 1) * value / p


if __name__ == "__main__":
    for q in (2, 3):
        z = lambda c: log(sum(np.exp(c * cos(2 * pi * k / q)) for k in range(q)) / q)
        for c in (0.3, 1.0, 2.0, 4.0, 8.0):
            chain = [("d=2", z(c))]
            for shape in ((2, 2, 2), (2, 2, 2, 2))[:2 if q == 2 else 1]:
                chain.append(("d=%d" % len(shape), q_value(shape, c, q)))
            ok = all(chain[i][1] >= chain[i + 1][1] - 1e-12 for i in range(len(chain) - 1))
            print("Z_%d c=%.1f " % (q, c) + "  ".join("%s %.6f" % t for t in chain), "ok" if ok else "VIOLATED", flush=True)
        for c in (1.0, 3.0):
            a = q_value((3, 3), c, q)
            b = q_value((3, 3, 3), c, q) if q == 2 else q_value((3, 3, 2), c, q)
            print("side 3, Z_%d c=%.1f: d=2 %.6f d=3 %.6f" % (q, c, a, b), "ok" if a >= b else "VIOLATED", flush=True)
