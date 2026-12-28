"""rc_gap.py -- calibration gap of the metrological posteriors (Corollary 7) on Task C, where the truth is known.

For each controller, day t contributes D_t = m_t - l_t: the true-miss fraction minus the loss that the controller sees.
    gap            mean of D_t over the test days; estimates the calibration gap of Eq. (17)
    gap_forecast   the gap implied by the MILO-LT forecast, (1/T) sum_t mean_s (1 - d)(P(K>=b|Z) - E[q|Z]);
                   needs published data only
    band           sqrt(2 ln(1/delta)/T), last term of Eq. (18)
    band_var       variance-dependent band of Appendix A.7 with the empirical variance of D_t
Also: does yesterday's residual 1{K>=b} - q predict today's (it would not under the condition of Corollary 7(c) with
L = 1), and how often is the forecast-informed posterior below the EB posterior on days without a warning.
-> rc_gap.csv, rc_gap_persistence.csv, rc_gap_order.csv"""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm
from data import load_panel, build_task, log_interval
from rc import online, static_threshold
from rc_post import q_post

ROOT, OUT = os.path.join(os.environ.get("MILO_RES", "results/runs"), "main"), os.environ.get("MILO_OUT", "results/tables")
ALPHAS, ETA, DELTA, IMAX = (0.02, 0.05, 0.10), 0.05, 0.05, 500


def expected_eb(t, mu, tau):
    """E[q_EB(I) | Z] when ln(measured concentration) ~ N(mu, tau^2)."""
    I = np.clip(t["I"][:, 0].astype(int), 0, IMAX)
    tab = np.full(IMAX + 1, np.nan)
    tab[I] = t["q_true"][:, 1:].sum(1)
    ok = np.isfinite(tab)
    tab = np.interp(np.arange(IMAX + 1), np.where(ok)[0], tab[ok])
    hi = (log_interval(np.arange(1, IMAX + 1), "PM10")[1] - t["m_lat"][0]) / t["sd_lat"][0]
    C = norm.cdf((hi[None] - mu[:, None]) / tau[:, None])
    return np.diff(np.concatenate([np.zeros((len(mu), 1)), C], 1), axis=1) @ tab[1:] + (1 - C[:, -1])


if __name__ == "__main__":
    stns, dates, V = load_panel()
    rows, pers, order = [], [], []
    for seed in range(5):
        t = build_task("C", stns, dates, V, seed=seed)
        iv, it = np.where(t["split"] == 1)[0], np.where(t["split"] == 2)[0]
        ge = lambda y, ix: (y[ix] >= 1).astype(float)
        ytr, yv, yt = ge(t["y_true"], it), ge(t["y"], iv), ge(t["y"], it)
        ebv, ebt = t["q_true"][iv, 1:].sum(1), t["q_true"][it, 1:].sum(1)
        day, stn = t["date"][it], t["stn"][it]
        inv = np.unique(day, return_inverse=True)[1]
        nS, T = np.bincount(inv), inv.max() + 1
        for bb in ("MLP", "GRU"):
            z = np.load(os.path.join(ROOT, f"C_LT_{bb}_s{seed}.npz"))
            qv, qt = q_post(t, iv, z["val_mu"], z["val_sig"]), q_post(t, it, z["test_mu"], z["test_sig"])
            pv, pt = z["val_p_true"][:, 1:].sum(1), z["test_p_true"][:, 1:].sum(1)
            mu, tau = z["test_mu"][:, 0], np.hypot(z["test_sig"][:, 0], t["s"][0])
            ref = {"EB": expected_eb(t, mu, tau), "forecast": pt, "published": 1 - norm.cdf((t["lt"][0, 0] - mu) / tau)}
            for a in ALPHAS:
                for nm, lv, lt_ in (("EB", ebv, ebt), ("forecast", qv, qt), ("published", yv, yt)):
                    lam1 = static_threshold(pv, lv, a)
                    d, path = online(pt, lt_, day, a, ETA, lam1)
                    dm = lambda x: np.bincount(inv, (1 - d) * x) / nS
                    D = dm(ytr) - dm(lt_)
                    L = np.log(1 / DELTA)
                    rows.append({"backbone": bb, "seed": seed, "alpha": a, "loss": nm, "T": T, "alarm": d.mean(),
                                 "risk_true": dm(ytr).mean(), "risk_loss": dm(lt_).mean(), "gap": D.mean(),
                                 "gap_se": D.std() / np.sqrt(T), "gap_forecast": dm(pt - ref[nm]).mean(),
                                 "finite_horizon": (lam1 + ETA * (1 - a)) / (ETA * T), "band": np.sqrt(2 * L / T),
                                 "band_var": np.sqrt(2 * D.var() * L / T) + 4 * L / (3 * T),
                                 "lag1_autocorr": np.corrcoef(D[1:], D[:-1])[0, 1], "mean_threshold": path.mean()})
            key = pd.MultiIndex.from_arrays([stn, pd.to_datetime(day)])
            ago = pd.MultiIndex.from_arrays([stn, pd.to_datetime(day) - pd.Timedelta(days=1)])
            for nm, q in (("EB", ebt), ("forecast", qt)):
                e = pd.Series(ytr - q, index=key)
                x = e.reindex(ago).to_numpy()
                ok = np.isfinite(x)
                x, y = x[ok] - x[ok].mean(), e.to_numpy()[ok] - e.to_numpy()[ok].mean()
                be = (x @ y) / (x @ x)
                se = np.sqrt((pd.Series(x * (y - be * x)).groupby(day[ok]).sum() ** 2).sum()) / (x @ x)   # clustered by day
                pers.append({"backbone": bb, "seed": seed, "posterior": nm, "pairs": int(ok.sum()),
                             "corr": np.corrcoef(x, y)[0, 1], "slope": be, "z": be / se})
            for lam in (0.20, 0.34, 0.48):
                nw = pt < lam
                order.append({"backbone": bb, "seed": seed, "forecast_below": lam, "share_forecast_le_EB": np.mean(qt[nw] <= ebt[nw]),
                              "mean_forecast_post": qt[nw].mean(), "mean_EB": ebt[nw].mean(), "true_rate": ytr[nw].mean()})
    G, P, O = pd.DataFrame(rows), pd.DataFrame(pers), pd.DataFrame(order)
    for nm, d in (("rc_gap", G), ("rc_gap_persistence", P), ("rc_gap_order", O)):
        d.to_csv(os.path.join(OUT, nm + ".csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(G.drop(columns=["backbone", "seed"]).groupby(["alpha", "loss"]).mean().round(4).to_string())
    print("\nrange of the gap over ten runs\n", G.groupby(["alpha", "loss"])["gap"].agg(["min", "max"]).round(4).to_string())
    print("\n", P.groupby("posterior")[["pairs", "corr", "slope", "z"]].mean().round(3).to_string())
    print("\n", O.groupby("forecast_below")[["share_forecast_le_EB", "mean_forecast_post", "mean_EB", "true_rate"]].mean().round(3).to_string())
