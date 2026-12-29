"""The two explicit bounds, for the Wilson (Euclidean) and Kogut-Susskind (Hamiltonian) theories.

Euclidean:    mf(c) <= q_d(c) <= ln z(c),   q_d(c) = (d-1) ln Z_d(c/(d-1)) / P_d
Hamiltonian:  anderson(c) <= e_d(c/(d-1)) <= hartree(c),  e_d = ground energy per link
"""
from functools import lru_cache
from math import log, pi, sqrt

import numpy as np

# one-link laws as (values of phi, weights) on a quadrature grid
_theta = 2 * pi * np.arange(2048) / 2048


def _su2():
    k = np.arange(1, 401)
    x = np.cos(k * pi / 401)
    w = np.sin(k * pi / 401) ** 2
    return x, w / w.sum()


def _su3():
    n = 360
    t = 2 * pi * np.arange(n) / n
    a, b = np.meshgrid(t, t)
    z = np.stack([np.exp(1j * a), np.exp(1j * b), np.exp(-1j * (a + b))])
    weight = (np.abs((z[0] - z[1]) * (z[1] - z[2]) * (z[2] - z[0])) ** 2).ravel()
    values = (z.real.sum(axis=0) / 3).ravel()
    return values, weight / weight.sum()


def law(group):
    if group == "su2":
        return _su2()
    if group == "su3":
        return _su3()
    if group == "u1":
        return np.cos(_theta), np.full(len(_theta), 1 / len(_theta))
    q = int(group[1:])                                             # "z2", "z3", ...
    return np.cos(2 * pi * np.arange(q) / q), np.full(q, 1 / q)


@lru_cache(maxsize=None)
def _law(group):
    return law(group)


def ln_z(group, c):
    """ln of the one-plaquette integral, and its derivative."""
    if group == "un":                                              # Gross-Witten-Wadia, divided by N^2
        return (c * c / 4, c / 2) if c <= 1 else (c - log(c) / 2 - 0.75, 1 - 1 / (2 * c))
    x, w = _law(group)
    e = c * x
    m = e.max()
    p = w * np.exp(e - m)
    total = p.sum()
    return m + log(total), float((p * x).sum() / total)


def mean_field(group, c):
    """sup over one-link laws of c m^4 - 2 I(m); returns the value and the maximising m."""
    if group == "un":
        m = np.linspace(0, 0.9999, 20001)
        rate = np.where(m <= 0.5, m * m, 0.25 - np.log(2 * (1 - m)) / 2)
        value = c * m ** 4 - 2 * rate
        i = int(value.argmax())
        return float(value[i]), float(m[i])
    t, f, m = _tilted(group)
    value = c * m ** 4 - 2 * (t * m - f)
    i = int(value.argmax())
    return (float(value[i]), float(m[i])) if value[i] > 0 else (0.0, 0.0)


@lru_cache(maxsize=None)
def _tilted(group):
    """ln z and its derivative on one fixed grid of tilts, reused for every c."""
    t = np.concatenate([np.linspace(0, 12, 601), np.linspace(12, 260, 621)[1:]])
    pairs = np.array([ln_z(group, s) for s in t])
    return t, pairs[:, 0], pairs[:, 1]


# ---------------------------------------------------------------- Hamiltonian, U(1) and Z_2
_n = np.arange(-40, 41)
_cos = 0.5 * (np.eye(81, k=1) + np.eye(81, k=-1))


def anderson(group, h, c):
    """Half the ground energy of one plaquette with electric weight h/2 on each of its four links."""
    if group == "u1":
        return 0.5 * float(np.linalg.eigvalsh(np.diag(h * _n ** 2.0) + c * (np.eye(81) - _cos))[0])
    return 0.5 * (c + 2 * h - sqrt(4 * h * h + c * c))             # Z_2


def hartree(group, h, c):
    """Best product state, energy per link."""
    if group == "u1":
        best = c / 2
        for k in np.concatenate([np.linspace(0, 6, 121), np.linspace(6, 6 + 4 * c, 121)[1:]]):
            values, vectors = np.linalg.eigh(np.diag(h / 2 * _n ** 2.0) - k * _cos)
            v = vectors[:, 0]
            m = float(v @ _cos @ v)
            kinetic = float(h / 2 * ((_n ** 2.0) * v * v).sum())
            best = min(best, kinetic + c / 2 * (1 - m ** 4))
        return best
    m = np.linspace(0, 1, 4001)                                    # Z_2: <Z> = m, <X> = sqrt(1-m^2)
    return float(np.min(h * (1 - np.sqrt(1 - m * m)) + c / 2 * (1 - m ** 4)))
