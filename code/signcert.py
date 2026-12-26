"""Sign-tracking derivative certificate for spline networks (range-closed and
sigmoid-wrapped), by interval arithmetic on value, gradient and Hessian over
boxes of the input domain, with branch and bound.

Soundness rests on three facts:
  1. On a knot span, the q-th derivative of a B-spline of degree p is a B-spline
     of degree p - q whose coefficients are h^-q Delta^q c, so on that span it
     lies in the convex hull of the p - q + 1 active coefficients (convex-hull
     property). Over an interval of inputs we take the hull over every span
     the interval touches.
  2. u = 2 sigma(z) - 1 has u' unimodal with maximum 1/2 at z = 0, and u''
     extreme only at the ends of an interval or at z = logit((3 +- sqrt 3)/6),
     so its ranges over an interval are exact.
  3. Interval arithmetic (forward mode, with signs) contains every value the
     real derivative can take for any x in the box.
The certificate is the largest box bound over a set of boxes that covers
[-1, 1]^d, so it bounds the derivative everywhere. It uses float64 without
outward rounding; the rounding error is far below the reported digits.

M1 = sup ||grad f||_1 and M2 = sup max_{u,v in {+-1}^d} u^T H v, the same
l_inf -> R norms as the layer-wise certificate."""
import itertools
import numpy as np

S_STAR = [np.log(s / (1 - s)) for s in ((3 - np.sqrt(3)) / 6, (3 + np.sqrt(3)) / 6)]


def window_hulls(C, G, p, q):
    """per span s, min and max of the coefficients of phi^(q) active on s:
    arrays (n_out, n_in, G)"""
    h = 2.0 / G
    D = np.array(C, dtype=np.float64)
    for _ in range(q):
        D = D[..., 1:] - D[..., :-1]
    D = D * h ** -q
    k = p - q + 1
    lo = np.stack([D[..., s:s + k].min(-1) for s in range(G)], -1)
    hi = np.stack([D[..., s:s + k].max(-1) for s in range(G)], -1)
    return lo, hi


def edge_range(hull, a, b, G):
    """range of phi^(q) for every edge over inputs in [a, b] (N, n_in) -> (N, n_out, n_in) x 2"""
    lo_s, hi_s = hull
    h = 2.0 / G
    s0 = np.clip(np.floor((a + 1) / h).astype(int), 0, G - 1)
    s1 = np.clip(np.floor((b + 1) / h).astype(int), 0, G - 1)
    s = np.arange(G)
    m = (s[None, None, :] >= s0[..., None]) & (s[None, None, :] <= s1[..., None])   # (N, n_in, G)
    lo = np.where(m[:, None], lo_s[None], np.inf).min(-1)
    hi = np.where(m[:, None], hi_s[None], -np.inf).max(-1)
    return lo, hi


def imul(al, ah, bl, bh):
    c = np.stack([al * bl, al * bh, ah * bl, ah * bh])
    return c.min(0), c.max(0)


def isq(al, ah):
    """range of x^2 over [al, ah]"""
    lo = np.where((al <= 0) & (ah >= 0), 0.0, np.minimum(al * al, ah * ah))
    return lo, np.maximum(al * al, ah * ah)


def outer(gl, gh):
    """range of g_k g_l: (N, n, d) -> (N, n, d, d)"""
    lo, hi = imul(gl[..., :, None], gh[..., :, None], gl[..., None, :], gh[..., None, :])
    d = gl.shape[-1]
    sl, sh = isq(gl, gh)
    i = np.arange(d)
    lo[..., i, i] = sl
    hi[..., i, i] = sh
    return lo, hi


def u_ranges(zl, zh):
    sg = lambda z: 1 / (1 + np.exp(-z))
    u1 = lambda z: 2 * sg(z) * (1 - sg(z))
    u2 = lambda z: 2 * sg(z) * (1 - sg(z)) * (1 - 2 * sg(z))
    vl, vh = 2 * sg(zl) - 1, 2 * sg(zh) - 1
    d1l = np.minimum(u1(zl), u1(zh))
    d1h = np.where((zl <= 0) & (zh >= 0), 0.5, np.maximum(u1(zl), u1(zh)))
    cand = [u2(zl), u2(zh)]
    for zs in S_STAR:
        inside = (zl <= zs) & (zh >= zs)
        cand.append(np.where(inside, u2(zs), np.nan))
    cand = np.stack(cand)
    d2l, d2h = np.nanmin(cand, 0), np.nanmax(cand, 0)
    return (vl, vh), (d1l, d1h), (d2l, d2h)


class Net:
    """layers: list of (C (n_out, n_in, nb), w (n_out, n_in) >= 0); sigmoid after
    every layer but the last if sig; output scaled by |scale|."""

    def __init__(self, Cs, ws, G, p, sig, scale=1.0):
        self.G, self.p, self.sig, self.scale = G, p, sig, abs(scale)
        self.layers = []
        for C, w in zip(Cs, ws):
            C = np.array(C, dtype=np.float64)
            self.layers.append(dict(w=np.array(w, dtype=np.float64),
                                    hull=[window_hulls(C, G, p, q) for q in (0, 1, 2)]))

    def box_bounds(self, a, b, second=True):
        """a, b: (N, d) box corners -> (M1 bound, M2 bound or None) per box"""
        N, d = a.shape
        vl, vh = a.copy(), b.copy()
        gl = np.broadcast_to(np.eye(d), (N, d, d)).copy()
        gh = gl.copy()
        Hl = Hh = np.zeros((N, d, d, d)) if second else None
        L = len(self.layers)
        for li, lay in enumerate(self.layers):
            w = lay["w"][None]
            p0 = edge_range(lay["hull"][0], np.clip(vl, -1, 1), np.clip(vh, -1, 1), self.G)
            p1 = edge_range(lay["hull"][1], np.clip(vl, -1, 1), np.clip(vh, -1, 1), self.G)
            nvl = (w * p0[0]).sum(-1)
            nvh = (w * p0[1]).sum(-1)
            t = imul(p1[0][..., None], p1[1][..., None], gl[:, None], gh[:, None])   # (N, o, i, d)
            ngl = (w[..., None] * t[0]).sum(2)
            ngh = (w[..., None] * t[1]).sum(2)
            if second:
                p2 = edge_range(lay["hull"][2], np.clip(vl, -1, 1), np.clip(vh, -1, 1), self.G)
                GGl, GGh = outer(gl, gh)
                t2 = imul(p2[0][..., None, None], p2[1][..., None, None], GGl[:, None], GGh[:, None])
                t3 = imul(p1[0][..., None, None], p1[1][..., None, None], Hl[:, None], Hh[:, None])
                nHl = (w[..., None, None] * (t2[0] + t3[0])).sum(2)
                nHh = (w[..., None, None] * (t2[1] + t3[1])).sum(2)
            vl, vh, gl, gh = nvl, nvh, ngl, ngh
            if second:
                Hl, Hh = nHl, nHh
            if self.sig and li < L - 1:
                (vl, vh), s1, s2 = u_ranges(vl, vh)
                ngl, ngh = imul(s1[0][..., None], s1[1][..., None], gl, gh)
                if second:
                    GGl, GGh = outer(gl, gh)
                    t2 = imul(s2[0][..., None, None], s2[1][..., None, None], GGl, GGh)
                    t3 = imul(s1[0][..., None, None], s1[1][..., None, None], Hl, Hh)
                    Hl, Hh = t2[0] + t3[0], t2[1] + t3[1]
                gl, gh = ngl, ngh
        g = np.maximum(np.abs(gl[:, 0]), np.abs(gh[:, 0]))
        m1 = g.sum(-1) * self.scale
        if not second:
            return m1, None
        Hl, Hh = Hl[:, 0], Hh[:, 0]
        # max over u, v in {+-1}^d of sum_ab max(u_a v_b L_ab, u_a v_b U_ab): for fixed u the
        # objective separates over b, so v_b takes whichever sign gives the larger column sum
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=d)))
        m2 = np.full(N, -np.inf)
        for u in signs:
            ua = u[None, :, None]
            plus = np.maximum(ua * Hl, ua * Hh).sum(1)        # v_b = +1, (N, d)
            minus = np.maximum(-ua * Hl, -ua * Hh).sum(1)     # v_b = -1
            m2 = np.maximum(m2, np.maximum(plus, minus).sum(1))
        return m1, m2 * self.scale


def certify(net, d, which, budget=8192, batch=256, chunk=512):
    """branch and bound for M1 (which=0) or M2 (which=1); returns the
    certificate (max over covering leaves) and the number of boxes evaluated"""
    k0 = max(2, int(round(256 ** (1.0 / d))))
    edges = np.linspace(-1, 1, k0 + 1)
    idx = np.array(list(itertools.product(range(k0), repeat=d)))
    a, b = edges[idx], edges[idx + 1]

    def ev(a, b):
        out = []
        for i in range(0, len(a), chunk):
            r = net.box_bounds(a[i:i + chunk], b[i:i + chunk], second=(which == 1))
            out.append(r[which])
        return np.concatenate(out)

    v = ev(a, b)
    n_eval = len(a)
    while n_eval + 2 * batch <= budget:
        top = np.argsort(-v)[:batch]
        keep = np.setdiff1d(np.arange(len(a)), top)
        ta, tb = a[top], b[top]
        dim = np.argmax(tb - ta, axis=1)
        mid = 0.5 * (ta[np.arange(len(top)), dim] + tb[np.arange(len(top)), dim])
        b1 = tb.copy(); b1[np.arange(len(top)), dim] = mid
        a2 = ta.copy(); a2[np.arange(len(top)), dim] = mid
        na = np.concatenate([ta, a2]); nb = np.concatenate([b1, tb])
        nv = ev(na, nb)
        n_eval += len(na)
        a = np.concatenate([a[keep], na]); b = np.concatenate([b[keep], nb]); v = np.concatenate([v[keep], nv])
    return float(v.max()), n_eval


# ----------------------------------------------------------------- RecurJac-style backward recursion
def _jac_backward(self, a, b):
    """First-derivative bound per box by the backward recursion of RecurJac
    (Zhang, Zhang and Hsieh, AAAI 2019), adapted to spline edges: value ranges
    go forward as in box_bounds; then a row of intervals Y = d out / d h is
    carried from the output back to the inputs, Y_i <- sum_j Y_j (w_ji R^1_ji),
    with Y_j <- Y_j S^1_j at each sigmoid. Returns M1 bounds (N,)."""
    N, d = a.shape
    vl, vh = a.copy(), b.copy()
    edges, sigs = [], []
    L = len(self.layers)
    for li, lay in enumerate(self.layers):
        w = lay["w"][None]
        cl, ch = np.clip(vl, -1, 1), np.clip(vh, -1, 1)
        p0 = edge_range(lay["hull"][0], cl, ch, self.G)
        p1 = edge_range(lay["hull"][1], cl, ch, self.G)
        edges.append((w * p1[0], w * p1[1]))            # (N, o, i), w >= 0
        vl, vh = (w * p0[0]).sum(-1), (w * p0[1]).sum(-1)
        if self.sig and li < L - 1:
            (vl, vh), s1, _ = u_ranges(vl, vh)
            sigs.append(s1)
        else:
            sigs.append(None)
    Yl, Yh = np.ones((N, 1)), np.ones((N, 1))
    for li in range(L - 1, -1, -1):
        if sigs[li] is not None:
            Yl, Yh = imul(Yl, Yh, sigs[li][0], sigs[li][1])
        El, Eh = edges[li]
        t = imul(Yl[..., None], Yh[..., None], El, Eh)    # (N, o, i)
        Yl, Yh = t[0].sum(1), t[1].sum(1)
    return np.maximum(np.abs(Yl), np.abs(Yh)).sum(-1) * self.scale


Net.jac_backward = _jac_backward


def certify_backward(net, d, budget=8192, batch=256, chunk=512):
    """branch and bound for M1 with the RecurJac-style recursion, same scheme as certify"""
    class _W:
        def box_bounds(self_, a, b, second=False):
            return net.jac_backward(a, b), None
    return certify(_W(), d, 0, budget, batch, chunk)
