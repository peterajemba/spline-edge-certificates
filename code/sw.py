"""Sigmoid-wrapped KAN in the published setup of Southworth, McBride and Lu
(arXiv 2612.35972, Section 2), adapted to the small regression tasks of E2.

What follows their paper:
  * edges phi(x) = sum_j c_j B_j(x), quadratic B-splines (p = 2) on uniform
    knots, no base branch, sum aggregation;
  * three hidden layers [d, w, w, w, 1], a sigmoid after every hidden layer,
    no sigmoid at the output;
  * inputs mapped by the empirical CDF of the training values (small noise to
    break ties);
  * initialization on the coarsest grid: c ~ N(0, s^2 / (F beta)), then one
    LSUV pass so that every layer output has std s (0.5 hidden, 0.1 output);
  * penalty lambda * mean over edges of the integrated squared second
    derivative, exact for p = 2;
  * multilevel training on grids of 3, 6 and 12 intervals with exact knot
    insertion of the lowest-validation-loss state of each level, a fresh Adam
    state per level, and their warmup-stable-decay schedule with stall tests;
  * the reported model is the best-validation state over all levels.

What differs (stated in the paper text): our grid is [-1, 1] and the squashing
map is u = 2 sigmoid(z) - 1, an affine change of their [0, 1] grid and sigmoid
that gives the same function class; their penalty integral over [0, 1] equals 8
times ours over [-1, 1], so we multiply by 8 to keep their lambda scale; an
"epoch" is EPOCH_STEPS full-batch Adam steps on our 1,000 training points;
width w = 8 as for every other family here.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
import optax
from splines import bspline_basis, diff_q, compose_bounds, SQUASH_BOUNDS

P_DEG = 2
GRIDS = (3, 6, 12)
EPOCH_STEPS = 10


# ----------------------------------------------------------------- input map
class ECDF:
    """u = 2 F(x) - 1 per feature, F the empirical CDF of the training values
    (fraction of training values strictly below x), ties broken by tiny noise."""

    def __init__(self, Xtr, rng):
        self.sorted = np.sort(Xtr + 1e-9 * rng.standard_normal(Xtr.shape), axis=0)
        self.n = Xtr.shape[0]

    def __call__(self, X):
        cols = [np.searchsorted(self.sorted[:, i], X[:, i], side="left") for i in range(X.shape[1])]
        F = np.stack(cols, axis=1) / self.n
        return 2.0 * F - 1.0


# ----------------------------------------------------------------- network
def forward(Cs, x, G):
    h = x
    L = len(Cs)
    hid = []
    for li, C in enumerate(Cs):
        B = bspline_basis(h, G, P_DEG)
        z = jnp.einsum("nib,oib->no", B, C)
        h = z if li == L - 1 else 2 * jax.nn.sigmoid(z) - 1
        hid.append(h)
    return h[:, 0], hid[:-1]


def init(key, widths, G, X):
    """Their N(0, s^2/(F beta)) draw followed by one exact LSUV pass."""
    xs = jnp.linspace(-1, 1, 20001)
    beta = float(jnp.mean(jnp.sum(bspline_basis(xs, G, P_DEG) ** 2, axis=1)))
    Cs = []
    h = jnp.asarray(X)
    L = len(widths) - 1
    for i in range(L):
        key, sub = jax.random.split(key)
        s = 0.1 if i == L - 1 else 0.5
        F = widths[i]
        C = jax.random.normal(sub, (widths[i + 1], F, G + P_DEG)) * s / math.sqrt(F * beta)
        B = bspline_basis(h, G, P_DEG)
        z = jnp.einsum("nib,oib->no", B, C)
        C = C * (s / (jnp.std(z, axis=0) + 1e-12))[:, None, None]
        z = jnp.einsum("nib,oib->no", B, C)
        h = 2 * jax.nn.sigmoid(z) - 1
        Cs.append(C)
    return Cs


def penalty(Cs, G):
    """Mean over edges of int_0^1 (phi'')^2 in their [0, 1] coordinates:
    8 * h^-3 * ||Delta^2 c||^2 with h = 2/G on our [-1, 1] grid (exact, p = 2)."""
    h = 2.0 / G
    tot = sum(jnp.sum(diff_q(C, 2) ** 2) for C in Cs)
    ne = sum(C.shape[0] * C.shape[1] for C in Cs)
    return 8.0 * tot * h ** -3 / ne


def refine(Cs, G):
    """Exact knot insertion G -> 2G on [-1, 1]: the coarse spline lies in the
    fine spline space, so a least-squares fit on a dense grid recovers it."""
    xs = np.linspace(-1, 1, 4001)
    Bc = np.array(bspline_basis(jnp.asarray(xs), G, P_DEG))
    Bf = np.array(bspline_basis(jnp.asarray(xs), 2 * G, P_DEG))
    # x = 1 falls outside the half-open last span; use the left limit there
    Bc[-1] = np.asarray(bspline_basis(jnp.asarray([1 - 1e-12]), G, P_DEG))[0]
    Bf[-1] = np.asarray(bspline_basis(jnp.asarray([1 - 1e-12]), 2 * G, P_DEG))[0]
    T, *_ = np.linalg.lstsq(Bf, Bc, rcond=None)          # (2G+p, G+p)
    err = np.max(np.abs(Bf @ T - Bc))
    assert err < 1e-5, err   # float32 rounding
    T = jnp.asarray(T)
    return [jnp.einsum("fc,oic->oif", T, C) for C in Cs]


# ----------------------------------------------------------------- schedule
class Stall:
    def __init__(self, n, tau, m):
        self.n, self.tau, self.m = n, tau, m
        self.e = []
        self.hits = 0

    def update(self, val_loss):
        x = math.log(max(val_loss, 1e-30))
        self.e.append(x if not self.e else 0.8 * self.e[-1] + 0.2 * x)
        k = len(self.e) - 1
        if k >= self.n and self.e[k - self.n] - self.e[k] < self.tau:
            self.hits += 1
        else:
            self.hits = 0
        return self.hits >= self.m


def train(Xtr, ytr, Xva, yva, lam, lr, seed, width=8, depth=3, coarse_budget=40, total_budget=300):
    d = Xtr.shape[1]
    widths = [d] + [width] * depth + [1]
    Xtr = jnp.asarray(Xtr); ytr = jnp.asarray(ytr); Xva = jnp.asarray(Xva); yva = jnp.asarray(yva)
    key = jax.random.PRNGKey(seed)
    Cs = init(key, widths, GRIDS[0], Xtr)
    best_metric = (float("inf"), None, None)   # (val rmse, Cs, G)
    epochs_used = 0
    log = []
    for level, G in enumerate(GRIDS):
        final = level == len(GRIDS) - 1
        if level > 0:
            Cs = refine(level_best[1], GRIDS[level - 1])
        opt = optax.adam(1.0)
        state = opt.init(Cs)

        def loss(C, G=G):
            r = forward(C, Xtr, G)[0] - ytr
            return jnp.mean(r ** 2) + lam * penalty(C, G)

        @jax.jit
        def step(C, s, rate, G=G):
            g = jax.grad(loss)(C)
            u, s = opt.update(g, s, C)
            u = jax.tree_util.tree_map(lambda a: -rate * a, u)  # adam(1.0) gives -direction; scale
            return jax.tree_util.tree_map(lambda a, b: a - b, C, u), s

        evalv = jax.jit(lambda C, G=G: jnp.mean((forward(C, Xva, G)[0] - yva) ** 2))
        stall = Stall(*( (20, 0.002, 5) if final else (5, 0.025, 1) ))
        budget = (total_budget - epochs_used) if final else coarse_budget
        level_best = (float("inf"), Cs)
        k = 0
        decay_start, decay_len, decay_floor = None, None, None
        since_improve = 0
        while k < budget:
            # learning-rate multiplier: warmup 0.1 -> 1 over 2 epochs, stable, then cosine decay
            if decay_start is None:
                mult = min(1.0, 0.1 + 0.9 * k / 2.0)
            else:
                t = min(1.0, (k - decay_start) / decay_len)
                lo = decay_floor
                mult = lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t))
            rate = lr * mult
            for _ in range(EPOCH_STEPS):
                Cs, state = step(Cs, state, rate)
            k += 1
            vl = float(evalv(Cs))
            if vl < level_best[0]:
                level_best = (vl, Cs); since_improve = 0
            else:
                since_improve += 1
            vr = math.sqrt(vl)
            if vr < best_metric[0]:
                best_metric = (vr, Cs, G)
            log.append((G, k, vl))
            if decay_start is None:
                stalled = stall.update(vl)
                left = budget - k
                if final:
                    if stalled:
                        decay_start, decay_len, decay_floor = k, 30, 0.01
                    elif left <= 30:
                        decay_start, decay_len, decay_floor = k, max(left, 1), 0.01
                else:
                    if stalled:
                        decay_start, decay_len, decay_floor = k, int(np.clip(0.1 * k, 5, 20)), 0.1
                    elif left <= int(np.clip(0.1 * k, 5, 20)):
                        decay_start, decay_len, decay_floor = k, max(left, 1), 0.1
            else:
                done = (k - decay_start) >= decay_len
                if not final and done:
                    break
                if final and done and since_improve >= 10:
                    break
        epochs_used += k
    _, Cbest, Gbest = best_metric
    return Cbest, Gbest, epochs_used, log


def bounds(Cs, G):
    """Remark 1 bounds (M1, M2) in u-coordinates, sum aggregation, p = 2:
    phi'' is piecewise constant with |phi''| <= h^-2 ||Delta^2 c||_inf, and
    phi' is Lipschitz with that constant, which is what the q = p case uses."""
    h = 2.0 / G
    M = None
    L = len(Cs)
    for li, C in enumerate(Cs):
        a = [float(jnp.max(jnp.sum(jnp.max(jnp.abs(diff_q(C, q)), axis=-1) * h ** -q, axis=1))) for q in (1, 2)]
        a = a + [0.0]
        M = tuple(a) if M is None else compose_bounds(M, a)
        if li < L - 1:
            M = compose_bounds(M, SQUASH_BOUNDS)
    return M[0], M[1]
