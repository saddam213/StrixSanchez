r"""The coefficients of mm_dit.cc's EPI_SILU epilogue (DG_EPI=silu): silu(g) = max(g, 0) - a F(a), a = |g|, F(a) = 1 / (e^a + 1),
F a polynomial in z = min(a, 8) / 4 - 1 by Horner's rule with every step rounded to bf16.

    python silu_coefs.py [degree]

A least-squares fit, then a random search over the neighbouring bf16 coefficients for the smallest error of a F(a) in the
core's own arithmetic, over all bf16 values of a, weighted by a spread of gates (half N(-0.4, 0.8), half N(-1, 2): ACE Music's
DiT). F(8) must come out as 0, so that a gate past -8 is closed whatever its size. Takes about a minute.
"""
import sys

import numpy as np

TOP = 8.0


def r16(x):
    """float32 to bf16, nearest even"""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)


A = (np.arange(0x3580, 0x4220, dtype=np.uint32) << 16).view(np.float32)     # bf16 from 1e-6 to 40
WANT = A.astype(np.float64) / (np.exp(A.astype(np.float64)) + 1)


def weights():
    a = A.astype(np.float64)
    density = sum(np.exp(-0.5 * ((s * a - m) / d) ** 2) / d for s in (1, -1) for m, d in ((-0.4, 0.8), (-1.0, 2.0)))
    w = density * np.spacing(A).astype(np.float64)
    return w / w.sum()


W = weights()


def product(c, a=A):
    """a F(a) as the core computes it, c from the constant coefficient on"""
    z = r16(np.minimum(a, np.float32(TOP)) * np.float32(2 / TOP) - np.float32(1))
    p = np.full_like(a, c[-1])
    for v in c[-2::-1]:
        p = r16(p * z + v)
    return r16(a * p)


def cost(c):
    d = product(c).astype(np.float64)
    return (W * (d - WANT) ** 2).sum() + (d[-1] != 0)


def fit(degree):
    z = np.cos(np.pi * (np.arange(4001) + 0.5) / 4001)
    a = (z + 1) * TOP / 2
    left, c = 1 / (np.exp(a) + 1), np.zeros(degree + 1)
    for k in range(degree, -1, -1):                       # the highest first: fit the rest, round it, take it out
        w = np.maximum(a, 0.15)
        m = np.vstack([np.stack([z ** j for j in range(k + 1)], 1) * w[:, None], 1e3 * np.ones(k + 1)])
        c[k] = r16(np.array([np.linalg.lstsq(m, np.append(left * w, -1e3 * c.sum()), rcond=None)[0][k]], np.float32))[0]
        left = left - c[k] * z ** k
    return c.astype(np.float32)


def moved(v, k):
    u = np.array([v], np.float32).view(np.uint32)
    return (u + np.uint32((int(k) << 16) & 0xFFFFFFFF)).view(np.float32)[0]


def search(degree, seed, rounds=6000):
    rng = np.random.default_rng(seed)
    c = fit(degree)
    e = cost(c)
    best = e, c
    for i in range(rounds):
        n = c.copy()
        for j in rng.choice(degree + 1, size=rng.integers(1, 4), replace=False):
            n[j] = moved(n[j], rng.integers(-3, 4))
        f = cost(n)
        if f <= e or rng.random() < np.exp((e - f) / (e * 0.05 * max(1e-9, 1 - 1.2 * i / rounds))):
            c, e = n, f
            if e < best[0]:
                best = e, c
    return best


if __name__ == "__main__":
    degree = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    e, c = min((search(degree, s) for s in range(6)), key=lambda b: b[0])
    ideal = r16(WANT.astype(np.float32)).astype(np.float64)
    print(f"degree {degree}: error of a F(a) {np.sqrt(e):.2e} rms, at most {np.abs(product(c) - WANT).max():.1e} "
          f"(the exact one in bf16: {np.sqrt((W * (ideal - WANT) ** 2).sum()):.1e} rms)")
    print(", ".join(f"{float(v)!r}f" for v in c))
