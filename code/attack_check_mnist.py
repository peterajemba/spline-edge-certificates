"""Attack-strength check for E8. The range-closed network kept high PGD-20
accuracy at radii far above its training radius, which can mean the attack is
weak on it (gradient masking) rather than that it is robust. This retrains one
range-closed network (train eps 0.2, seed 0, as in E8), saves it, and on the
first 1,000 test images compares: PGD-20 with cross-entropy (as in E8),
PGD-200 with a margin loss and 5 random restarts at two step sizes, and a
transfer attack from PGD-200 examples made on an IBP-trained wide MLP.
Usage: python3 -I attack_check_mnist.py OUTFILE"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
import exp_mnist as M

N = 1000
out_file = sys.argv[1]
data = M.load(0, 58000)
(Xtr, ytr), _, (Xte, yte) = data
X, y = Xte[:N], yte[:N]
t0 = time.time()
P, fwd, marg = M.train("rc-ibp", Xtr, ytr, 0.2, 0, 6000)
np.save(os.path.join(os.path.dirname(out_file), "rc_ibp_eps0.2_seed0_params.npy"),
        np.array(jax.tree_util.tree_map(np.asarray, P), dtype=object), allow_pickle=True)
Pm, fm, _ = M.train("mlp-ibp-wide", Xtr, ytr, 0.2, 0, 6000)
print("trained", time.time() - t0, flush=True)


def margin_loss(f, Pp, Z, yy):
    z = f(Pp, Z)
    zy = jnp.take_along_axis(z, yy[:, None], 1)[:, 0]
    other = jnp.max(jnp.where(jax.nn.one_hot(yy, 10) > 0, -1e9, z), axis=1)
    return jnp.sum(other - zy)


def attack(f, Pp, Xa, ya, eps, steps, restarts, step_frac, loss="margin", seed=0):
    g = jax.jit(jax.grad(lambda Z, yy: margin_loss(f, Pp, Z, yy) if loss == "margin"
                         else M.ce(f(Pp, Z), yy) * len(yy)))
    pred = jax.jit(lambda Z: jnp.argmax(f(Pp, Z), 1))
    ok = np.ones(len(ya), bool)
    advs = np.array(Xa)
    key = jax.random.PRNGKey(seed)
    for r in range(restarts):
        for i in range(0, len(Xa), M.EVAL_CHUNK):
            x0, yy = jnp.asarray(Xa[i:i + M.EVAL_CHUNK]), jnp.asarray(ya[i:i + M.EVAL_CHUNK])
            key, sub = jax.random.split(key)
            Z = jnp.clip(x0 + jax.random.uniform(sub, x0.shape, minval=-eps, maxval=eps), -1, 1)
            for _ in range(steps):
                Z = Z + step_frac * eps * jnp.sign(g(Z, yy))
                Z = jnp.clip(jnp.clip(Z, x0 - eps, x0 + eps), -1, 1)
            hit = np.asarray(pred(Z) != yy)
            sl = slice(i, i + M.EVAL_CHUNK)
            newly = hit & ok[sl]
            advs[sl][newly] = np.asarray(Z)[newly]
            ok[sl] &= ~hit
    return ok, advs


res = {}
for eps in (0.2, 0.4, 0.6):
    clean = np.asarray(jnp.argmax(fwd(P, jnp.asarray(X)), 1)) == y
    a20, _ = attack(fwd, P, X, y, eps, 20, 1, 0.25, loss="ce")
    a200, _ = attack(fwd, P, X, y, eps, 200, 5, 0.05)
    a200b, _ = attack(fwd, P, X, y, eps, 200, 1, 0.25, seed=9)
    _, advm = attack(fm, Pm, X, y, eps, 200, 1, 0.05)
    tr = np.asarray(jnp.argmax(fwd(P, jnp.asarray(advm)), 1)) == y
    best = clean & a20 & a200 & a200b & tr
    mm = M.chunked(lambda Xc, yc: jax.jit(marg)(P, Xc, jnp.asarray(yc), eps), X, y).copy()
    mm[np.arange(N), y] = np.inf
    cert = (mm.min(1) > 0) & clean
    res[str(eps)] = dict(clean=float(clean.mean()), pgd20_ce=float((clean & a20).mean()),
                         pgd200_margin_5restarts=float((clean & a200).mean()),
                         pgd200_margin_bigstep=float((clean & a200b).mean()),
                         transfer_from_mlp=float((clean & tr).mean()),
                         all_attacks=float(best.mean()), certified_interval=float(cert.mean()),
                         certified_but_broken=int(np.sum(cert & ~best)))
    print(eps, res[str(eps)], flush=True)
json.dump(res, open(out_file, "w"), indent=1)
