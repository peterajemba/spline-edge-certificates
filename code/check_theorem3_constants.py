"""Numerical check of the closed-form rates in Theorem 3 (TNNLS draft, Section 5).

Dudley: R_n <= inf_a [4a + (12/sqrt(n)) * int_a^{R0} sqrt(K (R*/eps)^(d/r)) d eps].
Compares the integral, done numerically, with the three closed forms in the proof.
"""
import itertools
import numpy as np
from scipy.integrate import quad


def dudley(a, K, Rs, R0, d, r, n):
    if a >= R0:
        return 4 * a
    f = lambda e: np.sqrt(K * (Rs / e) ** (d / r) / n)
    return 4 * a + 12 * quad(f, a, R0, limit=200)[0]


rows, ok = 0, True
for K, Rs, frac in itertools.product([0.5, 2.7, 40.0], [1.0, 3.0, 25.0], [0.1, 0.5, 1.0]):
    R0 = frac * Rs
    for d, r in [(1, 1), (2, 2), (3, 2), (5, 3), (5, 2), (10, 3), (3, 1), (2, 1), (4, 2), (6, 3)]:
        for n in [50, 1000, 10**5]:
            s = d / (2 * r)
            if s < 1:
                got = dudley(0.0, K, Rs, R0, d, r, n)
                want = 12 * np.sqrt(K) / (1 - s) * Rs**s * R0 ** (1 - s) / np.sqrt(n)
                good = abs(got - want) <= 1e-6 * want
            elif s > 1:
                got = dudley(Rs * n ** (-r / d), K, Rs, R0, d, r, n)
                want = (4 + 12 * np.sqrt(K) / (s - 1)) * Rs * n ** (-r / d)
                good = got <= want * (1 + 1e-9)
            else:
                got = dudley(Rs / np.sqrt(n), K, Rs, R0, d, r, n)
                want = (4 + 6 * np.sqrt(K) * np.log(n)) * Rs / np.sqrt(n)
                good = got <= want * (1 + 1e-9)
            rows += 1
            ok &= bool(good)
            if not good:
                print("FAIL", K, Rs, R0, d, r, n, got, want)
print(f"{rows} cases checked; all closed forms hold: {ok}")
