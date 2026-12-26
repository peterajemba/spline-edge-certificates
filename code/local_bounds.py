"""Interval-propagated ("local") certificates for range-closed and
sigmoid-wrapped spline networks.

Idea. Range closure says every hidden value lies in [-1, 1]. A layer's edges
usually see only part of that interval. Propagate an interval box through the
network (sound over-approximation of the reachable set): for an edge whose
input lies in [a, b], only the B-spline coefficients whose basis functions are
non-zero on [a, b] matter, so
  value range  in [min, max] of those coefficients   (partition of unity)
  |phi^(q)|    <= h^-q * max |Delta^q c| over q-differences inside that window.
Splitting the input domain [-1, 1]^d into K^d cells and taking the largest
cell bound gives a certificate that holds on the whole domain, and the
per-cell bounds hold on each cell.

All arithmetic is numpy float64 on the trained float32 parameters.
"""
import math
import numpy as np


def _diff(w, q):
    for _ in range(q):
        w = w[..., 1:] - w[..., :-1]
    return w


def window_tables(C, qmax=3):
    """C: (n_out, n_in, n). Returns lo, hi, E[q] each (n_out, n_in, n, n):
    min / max coefficient and max |Delta^q c| over the window c[s..e]."""
    C = np.asarray(C, dtype=np.float64)
    no, ni, n = C.shape
    lo = np.zeros((no, ni, n, n)); hi = np.zeros((no, ni, n, n))
    E = {q: np.zeros((no, ni, n, n)) for q in range(1, qmax + 1)}
    for s in range(n):
        for e in range(s, n):
            w = C[..., s:e + 1]
            lo[..., s, e] = w.min(-1)
            hi[..., s, e] = w.max(-1)
            for q in range(1, qmax + 1):
                if e - s >= q:
                    E[q][..., s, e] = np.abs(_diff(w, q)).max(-1)
    return lo, hi, E


def active_window(a, b, G, p, eps=1e-7):
    """Coefficient index window [s, e] whose basis functions can be non-zero
    on [a, b] (arrays). Knots t_m = -1 + (m - p) h; span m is [t_m, t_m+1),
    m = p .. G+p-1; on span m the non-zero bases are k = m-p .. m."""
    h = 2.0 / G
    ma = np.clip(np.floor((a - eps + 1.0) / h), 0, G - 1).astype(int) + p
    mb = np.clip(np.floor((b + eps + 1.0) / h), 0, G - 1).astype(int) + p
    return ma - p, mb


def _gather(T, s, e):
    """T: (n_out, n_in, n, n); s, e: (cells, n_in) -> (cells, n_out, n_in)."""
    n_in = T.shape[1]
    Tt = np.transpose(T, (1, 2, 3, 0))          # (n_in, n, n, n_out)
    g = Tt[np.arange(n_in)[None, :], s, e]       # (cells, n_in, n_out)
    return np.transpose(g, (0, 2, 1))


def compose(inner, outer):
    f1, f2, f3 = inner
    g1, g2, g3 = outer
    return (g1 * f1, g1 * f2 + g2 * f1 ** 2, g1 * f3 + 3 * g2 * f1 * f2 + g3 * f1 ** 3)


def cell_boxes(d, K):
    """K^d cells of [-1, 1]^d: (cells, d, 2)."""
    if K == 1:
        return np.tile(np.array([-1.0, 1.0]), (1, d, 1))
    edges = np.linspace(-1.0, 1.0, K + 1)
    idx = np.array(np.meshgrid(*[np.arange(K)] * d, indexing="ij")).reshape(d, -1).T
    return np.stack([edges[idx], edges[idx + 1]], axis=-1)


def _softmax(W):
    W = np.asarray(W, dtype=np.float64)
    W = W - W.max(axis=1, keepdims=True)
    e = np.exp(W)
    return e / e.sum(axis=1, keepdims=True)


def rc_local_bounds(params, G, p, box):
    """Range-closed network. box: (cells, d, 2). Returns (M1, M2, M3) arrays
    (cells,), each a bound valid for every x in that cell, head included."""
    h = 2.0 / G
    M = None
    for C, Wl in zip(params["C"], params["W"]):
        w = _softmax(Wl)                                   # (n_out, n_in)
        lo, hi, E = window_tables(C)
        s, e = active_window(box[..., 0], box[..., 1], G, p)
        glo, ghi = _gather(lo, s, e), _gather(hi, s, e)    # (cells, n_out, n_in)
        a = []
        for q in (1, 2, 3):
            eq = _gather(E[q], s, e) * h ** -q
            a.append(np.max(np.einsum("coi,oi->co", eq, w), axis=1))
        a = tuple(a)
        M = a if M is None else compose(M, a)
        box = np.stack([np.einsum("coi,oi->co", glo, w), np.einsum("coi,oi->co", ghi, w)], axis=-1)
        box = np.clip(box, -1.0, 1.0)
    amax = float(np.max(np.abs(np.asarray(params["alpha"]))))
    return tuple(amax * m for m in M)


# derivatives of u(z) = 2 sigma(z) - 1, sound maxima of |u^(k)| over [zl, zh]
def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _u_derivs(z):
    s = _sig(z)
    d1 = s * (1 - s)
    d2 = d1 * (1 - 2 * s)
    d3 = d1 * (1 - 6 * s + 6 * s ** 2)
    return 2 * np.abs(d1), 2 * np.abs(d2), 2 * np.abs(d3)


# critical points of |sigma'|, |sigma''|, |sigma'''| (zeros of the next derivative)
_CRIT = [0.0, math.log(2 + math.sqrt(3)), -math.log(2 + math.sqrt(3)),
         math.log(5 + math.sqrt(24)), -math.log(5 + math.sqrt(24))]


def squash_local(zl, zh):
    """Max of |u'|, |u''|, |u'''| over [zl, zh], elementwise arrays: the max of
    each is at an end point or at an interior critical point."""
    cands = [zl, zh] + [np.where((zl <= c) & (c <= zh), c, zl) for c in _CRIT]
    vals = [_u_derivs(c) for c in cands]
    return tuple(np.max(np.stack([v[k] for v in vals]), axis=0) for k in range(3))


def sig_local_bounds(params, G, p, box):
    h = 2.0 / G
    M = None
    L = len(params["C"])
    for li, C in enumerate(params["C"]):
        lo, hi, E = window_tables(C)
        s, e = active_window(box[..., 0], box[..., 1], G, p)
        glo, ghi = _gather(lo, s, e), _gather(hi, s, e)
        a = tuple(np.max(np.sum(_gather(E[q], s, e) * h ** -q, axis=2), axis=1) for q in (1, 2, 3))
        M = a if M is None else compose(M, a)
        zl, zh = glo.sum(axis=2), ghi.sum(axis=2)          # (cells, n_out)
        if li < L - 1:
            sq = squash_local(zl, zh)
            M = compose(M, tuple(np.max(x, axis=1) for x in sq))
            box = np.stack([2 * _sig(zl) - 1, 2 * _sig(zh) - 1], axis=-1)
    return M


def cells_for(d, max_cells=4096, kmax=64):
    return int(min(kmax, max(1, math.floor(max_cells ** (1.0 / d) + 1e-9))))


def cell_index(X, K):
    """Cell index (row of cell_boxes) of each point X in [-1, 1]^d."""
    d = X.shape[1]
    k = np.clip(np.floor((X + 1.0) / 2.0 * K), 0, K - 1).astype(int)
    mult = K ** np.arange(d - 1, -1, -1)
    return k @ mult


# ----------------------------------------------------------------- node-wise recursion
# Theorem 2 takes the worst node of every layer before composing. Tracking a
# bound per node instead is still sound and tighter. For a node
# h'_j = sum_i w_ji phi_ji(h_i) and directions |u|, |v|, |w| <= 1 (l_inf),
# with g_q(i) >= sup |D^q h_i[u, ...]| and e_q(j, i) >= sup |phi_ji^(q)|:
#   g1'(j) = sum_i w_ji e1 g1(i)
#   g2'(j) = sum_i w_ji (e2 g1(i)^2 + e1 g2(i))
#   g3'(j) = sum_i w_ji (e3 g1(i)^3 + 3 e2 g1(i) g2(i) + e1 g3(i))
# (Faa di Bruno for a univariate edge; inputs start at g1 = 1, g2 = g3 = 0.)

def _node_step(g, e1, e2, e3, w):
    g1, g2, g3 = g                                   # (cells, n_in)
    G1 = np.einsum("coi,oi,ci->co", e1, w, g1)
    G2 = np.einsum("coi,oi,ci->co", e2, w, g1 ** 2) + np.einsum("coi,oi,ci->co", e1, w, g2)
    G3 = (np.einsum("coi,oi,ci->co", e3, w, g1 ** 3) + 3 * np.einsum("coi,oi,ci->co", e2, w, g1 * g2)
          + np.einsum("coi,oi,ci->co", e1, w, g3))
    return G1, G2, G3


def rc_node_bounds(params, G, p, box, propagate=True, reduce=True):
    """Node-wise certificate for a range-closed network on each cell of box
    (cells, d, 2). propagate=False uses the full grid at every hidden layer
    (no interval propagation). Returns (M1, M2, M3) per cell, head included."""
    h = 2.0 / G
    cells, d = box.shape[0], box.shape[1]
    g = (np.ones((cells, d)), np.zeros((cells, d)), np.zeros((cells, d)))
    for C, Wl in zip(params["C"], params["W"]):
        w = _softmax(Wl)
        lo, hi, E = window_tables(C)
        s, e = active_window(box[..., 0], box[..., 1], G, p)
        eq = [_gather(E[q], s, e) * h ** -q for q in (1, 2, 3)]
        g = _node_step(g, eq[0], eq[1], eq[2], w)
        if propagate:
            box = np.stack([np.einsum("coi,oi->co", _gather(lo, s, e), w),
                            np.einsum("coi,oi->co", _gather(hi, s, e), w)], axis=-1)
            box = np.clip(box, -1.0, 1.0)
        else:
            box = np.stack([-np.ones((cells, C.shape[0])), np.ones((cells, C.shape[0]))], axis=-1)
    alpha = np.abs(np.asarray(params["alpha"], dtype=np.float64))
    if not reduce:   # per output node, its own head weight: (cells, n_out)
        return tuple(alpha[None, :] * gq for gq in g)
    return tuple(float(alpha.max()) * np.max(gq, axis=1) for gq in g)


def sig_node_bounds(params, G, p, box, propagate=True, reduce=True):
    h = 2.0 / G
    cells, d = box.shape[0], box.shape[1]
    g = (np.ones((cells, d)), np.zeros((cells, d)), np.zeros((cells, d)))
    L = len(params["C"])
    for li, C in enumerate(params["C"]):
        n_out, n_in = C.shape[0], C.shape[1]
        lo, hi, E = window_tables(C)
        s, e = active_window(box[..., 0], box[..., 1], G, p)
        eq = [_gather(E[q], s, e) * h ** -q for q in (1, 2, 3)]
        g = _node_step(g, eq[0], eq[1], eq[2], np.ones((n_out, n_in)))
        if li < L - 1:
            zl, zh = _gather(lo, s, e).sum(axis=2), _gather(hi, s, e).sum(axis=2)
            if propagate:
                s1, s2, s3 = squash_local(zl, zh)
                box = np.stack([2 * _sig(zl) - 1, 2 * _sig(zh) - 1], axis=-1)
            else:
                s1, s2, s3 = (np.full((cells, n_out), v) for v in (0.5, 2 * math.sqrt(3) / 18, 0.25))
                box = np.stack([-np.ones((cells, n_out)), np.ones((cells, n_out))], axis=-1)
            g1, g2, g3 = g
            g = (s1 * g1, s2 * g1 ** 2 + s1 * g2, s3 * g1 ** 3 + 3 * s2 * g1 * g2 + s1 * g3)
    if not reduce:
        return g
    return tuple(np.max(gq, axis=1) for gq in g)
