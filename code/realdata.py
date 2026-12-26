"""Public regression data sets for E3 (OpenML-CTR23 versions, downloaded into
data/openml): airfoil self-noise (5 inputs), concrete compressive strength (8)
and California housing (8). Each seed draws its own split; features with skew
above 2 and no negative values are log1p-transformed, then every feature is
mapped to [-1, 1] by the training split's min and max (validation and test
values are clipped to [-1, 1]); the target is standardized on the training split."""
import os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "openml")
SETS = {"airfoil": ("airfoil_self_noise.arff", None), "concrete": ("concrete_compressive_strength.arff", None),
        "california": ("california_housing.arff", (4000, 2000, 4000))}


def read_arff(path):
    rows, on = [], False
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if line.lower().startswith("@data"):
            on = True
            continue
        if on:
            rows.append([float(x) for x in line.split(",")])
    return np.array(rows)


def load(name, seed):
    fn, sizes = SETS[name]
    A = read_arff(os.path.join(D, fn))
    X, y = A[:, :-1], A[:, -1]
    rng = np.random.default_rng(2000 + seed)
    idx = rng.permutation(len(y))
    if sizes is None:
        n = len(y); ntr, nva = int(0.6 * n), int(0.2 * n)
        tr, va, te = idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]
    else:
        a, b, c = sizes
        tr, va, te = idx[:a], idx[a:a + b], idx[a + b:a + b + c]
    Xtr = X[tr]
    skew = ((Xtr - Xtr.mean(0)) ** 3).mean(0) / Xtr.std(0) ** 3
    logc = (skew > 2) & (X.min(0) >= 0)
    T = lambda Z: np.where(logc, np.log1p(np.maximum(Z, 0)), Z)
    lo, hi = T(Xtr).min(0), T(Xtr).max(0)
    S = lambda Z: np.clip(2 * (T(Z) - lo) / (hi - lo) - 1, -1, 1)
    mu, sd = y[tr].mean(), y[tr].std()
    Y = lambda v: (v - mu) / sd
    return (S(X[tr]), Y(y[tr]), S(X[va]), Y(y[va]), S(X[te]), Y(y[te]), dict(logged=[int(i) for i in np.where(logc)[0]], sd=float(sd)))
