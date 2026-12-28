"""theory_checks.py -- numerical checks of Proposition 3, Corollary 7 and Eq. (20).

  prop3    (i)  three inputs with different class transition probabilities that share ONE exact fixed matrix
           (ii) random search for the largest number of zeros of the last component of Pr(K|z) Tbar - Pr(Y|z)
                on a line of constant sigma (Proposition 3(ii): at most 2m + 1)
  taskC    how far a fixed matrix is from exact on the Task C test inputs, with the fitted MILO-LT laws taken
           as the truth: best real matrix (least squares), best stochastic matrix (KL), and the population
           minimiser of the forward-corrected loss.   -> prop3_fixed_matrix.csv
  cor7     (i)  the persistent-truth counterexample: (A4) holds, yet no high-probability bound does
           (ii) a linear-Gaussian world in which the exact posterior given the published record is known
                (Kalman filter), so that (A4) holds by construction.   -> cor7_state_space.csv
  gap      the integral identity of Eq. (20)

usage: python theory_checks.py [prop3] [taskC] [cor7] [gap]      (default: all; taskC needs the NPZ files)"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.integrate import quad

Phi, phi = norm.cdf, norm.pdf
ROOT, OUT = os.path.join(os.environ.get("MILO_RES", "results/runs"), "main"), os.environ.get("MILO_OUT", "results/tables")


# ------------------------------------------------------------------------------------------- Proposition 3
def class_probs(mu, sd, cuts):
    """Pr(class k) for a Gaussian log-concentration; shape (n, m + 1)."""
    G = Phi((np.asarray(cuts)[None] - np.asarray(mu)[:, None]) / np.asarray(sd)[:, None])
    G = np.concatenate([np.zeros((len(G), 1)), G, np.ones((len(G), 1))], 1)
    return np.diff(G, axis=1)


def transition(mu, sg, s, c):
    """Pr(Y = j | K = k, z) for one cut-off, by quadrature (Eq. 14)."""
    T = np.zeros((2, 2))
    for k, (a, b) in enumerate([(mu - 12 * sg, c), (c, mu + 12 * sg)]):
        den = quad(lambda x: phi((x - mu) / sg) / sg, a, b, epsabs=1e-13, limit=400)[0]
        up = quad(lambda x: Phi((x - c) / s) * phi((x - mu) / sg) / sg, a, b, epsabs=1e-13, limit=400)[0]
        T[k] = [1 - up / den, up / den]
    return T


def three_inputs(sg=0.40, s=0.246, d=0.5):
    ta = np.hypot(sg, s)
    a = (Phi(d / ta) - Phi(-d / sg)) / (2 * Phi(d / sg) - 1)
    Tb = np.array([[a, 1 - a], [1 - a, a]])
    print(f"(i) sigma = {sg}, s = {s}, means at -{d}, 0, +{d} from the cut-off; fixed matrix with diagonal a = {a:.4f}")
    for mu in (-d, 0.0, d, d / 2):
        pk, py = class_probs([mu], [sg], [0.0])[0], class_probs([mu], [ta], [0.0])[0]
        T = transition(mu, sg, s, 0.0)
        tag = "" if mu != d / 2 else "   <- a fourth input breaks it"
        print(f"    mean {mu:+.2f}: Pr(Y=0|K=0) = {T[0, 0]:.4f}, Pr(Y=1|K=1) = {T[1, 1]:.4f}, "
              f"|Pr(K) Tbar - Pr(Y)| = {np.abs(pk @ Tb - py).max():.1e}{tag}")


def zero_count(m, trials=1500, seed=7):
    """Largest number of sign changes of h(mu) = b0 + sum_k b_k Phi((mu-c_k)/sigma) - Phi((mu-c_m)/tau) found for
    coefficients that interpolate m + 1 random zeros; values below a relative round-off level count as zero."""
    rng, grid, best = np.random.default_rng(seed), np.linspace(-12, 12, 6001), 0
    for _ in range(trials):
        c = np.sort(rng.normal(0, 1.2, m))
        if m > 1 and np.min(np.diff(c)) < 0.15:
            continue
        sg, ss = np.exp(rng.uniform(-1.2, 0.5, 2))
        U, v = Phi((grid[:, None] - c) / sg), Phi((grid - c[-1]) / np.hypot(sg, ss))
        ix = np.sort(rng.choice(np.where(np.abs(grid) < 3.5)[0], m + 1, replace=False))
        b = np.linalg.lstsq(np.column_stack([np.ones(m + 1), U[ix]]), v[ix], rcond=None)[0]
        h = b[0] + U @ b[1:] - v
        sgn = np.where(np.abs(h) < 1e-12 * (1 + np.abs(b).sum()), 0, np.sign(h))
        sgn = sgn[sgn != 0]
        best = max(best, int((np.diff(sgn) != 0).sum()))
    return best


def best_stochastic(PK, PY, iters=6000):
    """Row-stochastic matrix that minimises the mean KL(Pr(Y|z) || Pr(K|z) T) (convex; multiplicative updates)."""
    k = PK.shape[1]
    T = np.full((k, k), 0.5 / k) + 0.5 * np.eye(k)
    for _ in range(iters):
        T = T * (PK.T @ (PY / np.maximum(PK @ T, 1e-300)))
        T /= T.sum(1, keepdims=True)
    return T


def forward_minimiser(PY, T, iters=200):
    """argmin_p -sum_j y_j ln (p T)_j over the simplex, exactly: interior solution y T^-1 when it is non-negative,
    otherwise the best point on an edge (bisection on the derivative of a convex function)."""
    P = PY @ np.linalg.inv(T)
    bad = (P < 0).any(1)
    if bad.any():
        Y, k = PY[bad], T.shape[0]
        val, sol = np.full(len(Y), np.inf), np.zeros((len(Y), k))
        for i in range(k):
            for j in range(i + 1, k):
                lo, hi = np.zeros(len(Y)), np.ones(len(Y))
                for _ in range(60):
                    a = 0.5 * (lo + hi)
                    w = a[:, None] * T[i] + (1 - a)[:, None] * T[j]
                    g = -(Y * (T[i] - T[j]) / np.maximum(w, 1e-300)).sum(1)
                    lo, hi = np.where(g < 0, a, lo), np.where(g < 0, hi, a)
                w = a[:, None] * T[i] + (1 - a)[:, None] * T[j]
                f = -(Y * np.log(np.maximum(w, 1e-300))).sum(1)
                up = f < val
                val[up] = f[up]
                sol[up] = 0
                sol[up, i], sol[up, j] = a[up], 1 - a[up]
        P[bad] = sol
    return P


def task_c():
    from data import load_panel, build_task
    stns, dates, V = load_panel()
    tv = lambda P, Q: 0.5 * np.abs(P - Q).sum(1)
    rows = []
    for seed in range(5):
        t = build_task("C", stns, dates, V, seed=seed)
        s, cuts = t["s"][0], t["lt"][0]
        for bb in ("MLP", "GRU"):
            z = np.load(os.path.join(ROOT, f"C_LT_{bb}_s{seed}.npz"))
            mu, sg = z["test_mu"][:, 0], z["test_sig"][:, 0]
            PK, PY = class_probs(mu, sg, cuts), class_probs(mu, np.hypot(sg, s), cuts)
            Tls = np.linalg.lstsq(PK, PY, rcond=None)[0]                    # any real matrix
            Tb = best_stochastic(PK, PY)
            pF, pB = forward_minimiser(PY, t["T"]), forward_minimiser(PY, Tb)
            rows.append({"backbone": bb, "seed": seed, "n": len(mu),
                         "real_matrix_max_error": np.abs(PK @ Tls - PY).max(),
                         "real_matrix_rms_error": np.sqrt(np.mean((PK @ Tls - PY) ** 2)),
                         "tv_published": tv(PY, PK).mean(),
                         "tv_forward_eq12": tv(pF, PK).mean(), "max_forward_eq12": np.abs(pF - PK)[:, 0].max(),
                         "tv_forward_best": tv(pB, PK).mean(), "max_forward_best": np.abs(pB - PK)[:, 0].max(),
                         "low_bias_eq12": (pF - PK)[:, 1:].sum(1)[1 - PK[:, 0] < 0.3].mean(),
                         "high_bias_eq12": (pF - PK)[:, 1:].sum(1)[1 - PK[:, 0] > 0.8].mean()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "prop3_fixed_matrix.csv"), index=False)
    print(df.drop(columns=["backbone", "seed"]).agg(["mean", "min", "max"]).round(4).T.to_string())


# --------------------------------------------------------------------------------------------- Corollary 7
def persistent_truth(pi0=0.04, alpha=0.05, eta=0.05, lam1=1.0, T=1697, delta=0.01):
    """The true class never changes; the published record says nothing about it, so q_t = pi0 satisfies (A4)."""
    lam, warn, loss = lam1, 0, 0.0
    for _ in range(T):
        d = pi0 >= lam
        l = (1 - d) * pi0
        warn, loss, lam = warn + d, loss + l / T, min(1.0, lam - eta * (l - alpha))
    bound = alpha + (lam1 + eta * (1 - alpha)) / (eta * T) + np.sqrt(2 * np.log(1 / delta) / T)
    print(f"(i) persistent truth: {warn} warnings in {T} days, metrological risk {loss:.3f} <= alpha = {alpha}; the true-miss "
          f"risk is 1 with probability {pi0} and 0 otherwise\n    (mean {pi0}); the bound without the gap term is "
          f"{bound:.3f} at delta = {delta}, so it fails with probability {pi0} > delta")


def state_space(phi_=0.711, sd=0.432, s=0.246, c=-0.083, alpha=0.05, eta=0.05, lam1=0.35, T=1697, reps=4000, seed=0):
    """X_t = phi X_{t-1} + w_t, published value X_t + eps_t. Defaults: first-order persistence, spread, cut-off and noise
    of Task C. q = exact Pr(X_t >= c | published record) from the Kalman filter, or the EB posterior that uses the
    stationary law as prior and only the value of the day."""
    out = []
    for post in ("exact", "EB"):
        rng = np.random.default_rng(seed)
        sw2 = sd ** 2 * (1 - phi_ ** 2)
        x = rng.normal(0, sd, reps)
        mp, vp = np.zeros(reps), sd ** 2                                    # predictive law of X_1
        lam = np.full(reps, lam1)
        D, viol, unw = np.empty((T, reps)), 0, 0
        for t in range(T):
            xo = x + rng.normal(0, s, reps)
            K = vp / (vp + s * s)
            mf, vf = mp + K * (xo - mp), (1 - K) * vp
            ph = Phi((mp - c) / np.sqrt(vp))                                 # forecast from the record up to t - 1
            be = sd ** 2 / (sd ** 2 + s * s)
            q = Phi((mf - c) / np.sqrt(vf)) if post == "exact" else Phi((be * xo - c) / np.sqrt(be) / s)
            nw = ph < lam
            D[t] = nw * ((x >= c) - q)
            if t > 0:                                                        # exact Pr given the past TRUTH as well
                k1 = sw2 / (sw2 + s * s)
                m1 = phi_ * xprev + k1 * (xo - phi_ * xprev)
                pg = Phi((m1 - c) / np.sqrt((1 - k1) * sw2))
                viol += (pg[nw] <= q[nw] + 1e-12).sum()
                unw += nw.sum()
            lam = np.minimum(1.0, lam - eta * (nw * q - alpha))
            xprev = x
            x = phi_ * x + rng.normal(0, np.sqrt(sw2), reps)
            mp, vp = phi_ * mf, phi_ ** 2 * vf + sw2
        Db = D.mean(0)
        z = (D - D.mean()) / D.std()
        out.append({"phi": phi_, "s": s, "posterior": post, "mean_gap": Db.mean(), "mc_se": Db.std() / np.sqrt(reps),
                    "lag1_autocorr": float((z[1:] * z[:-1]).mean()), "sd_of_mean": Db.std(),
                    "sd_if_martingale": D.std() / np.sqrt(T), "variance_ratio": (Db.std() * np.sqrt(T) / D.std()) ** 2,
                    "share_exact_le_q": viol / unw})
    return out


def corollary7():
    persistent_truth()
    rows = []
    for kw in ({}, {"phi_": 0.9}, {"phi_": 0.9, "s": 0.5}, {"phi_": 0.98, "s": 0.5}):
        rows += state_space(**kw)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "cor7_state_space.csv"), index=False)
    print("(ii) linear-Gaussian world, T = 1697 days, 4000 replicates; 'exact' satisfies (A4) by construction")
    print(df.round(4).to_string(index=False))


def gap_identity():
    """Pr(K >= b | z) - Pr(Y >= b | z) = int_0^inf [1 - Phi(u/s)] [p(c+u|z) - p(c-u|z)] du  (Eq. 21)."""
    err = 0.0
    for mu in (-0.6, -0.1, 0.0, 0.3):
        for sg in (0.2, 0.45):
            for s in (0.125, 0.246):
                lhs = Phi(mu / sg) - Phi(mu / np.hypot(sg, s))
                rhs = quad(lambda u: (1 - Phi(u / s)) * (phi((u - mu) / sg) - phi((-u - mu) / sg)) / sg, 0, 12 * s, epsabs=1e-13)[0]
                err = max(err, abs(lhs - rhs))
    print(f"Eq. (20): largest difference between the two sides over 16 settings = {err:.1e}")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["prop3", "taskC", "cor7", "gap"]
    if "prop3" in todo:
        three_inputs()
        for m in (1, 2, 3):
            print(f"(ii) m = {m}: largest number of zeros found {zero_count(m)}, bound 2m + 1 = {2 * m + 1}")
    if "taskC" in todo:
        task_c()
    if "cor7" in todo:
        corollary7()
    if "gap" in todo:
        gap_identity()
