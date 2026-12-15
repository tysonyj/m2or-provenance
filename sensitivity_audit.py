#!/usr/bin/env python3
"""Two audits asked for at review, both from released predictions, no refitting.

R1  Exact tie expectation.  The screening measures break ties at random and
    average draws.  For a predictor constant inside a group (the priors) the
    exact expectation of the hypergeometric draw is available in closed form,
    and the question is whether using it in place of the Monte Carlo value
    changes any inversion verdict.

R2  Bootstrap seed.  Every interval in the OC20 analyses comes from one
    cluster bootstrap with seed 2026.  The question is whether the verdicts
    hold under other seeds.  Also reports, for the OC20 published-checkpoint
    comparison, the Bonferroni-adjusted intervals over the whole family, so
    the manuscript can say whether the individual intervals are the binding
    ones.

Usage: python3 sensitivity_audit.py --preds DIR --relax DIR --out results
"""
import argparse, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalysis as C
import materials as M

BUDGET = 10


def exact_found(y, g, budget=BUDGET):
    """Expected positives in a budget of `budget` drawn uniformly at random
    without replacement from each eligible group, per ten candidates assayed:
    for a group with n candidates and p positives, k = min(budget, n) draws
    give k*p/n in expectation (hypergeometric mean), with no simulation."""
    out = []
    for grp in np.unique(g):
        m = g == grp
        n, p = int(m.sum()), int(y[m].sum())
        if n < BUDGET or p == 0 or p == n:
            continue
        k = min(budget, n)
        out.append(10.0 * (k * p / n) / k)
    return float(np.mean(out)) if out else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--relax", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=os.path.join(
        os.environ.get("CS_WORKDIR", "."), ".cache", "oc20"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    from sklearn.model_selection import KFold

    D = C.add_bulk_composition(C.load_oc20(a.cache), a.cache)
    y, g = D.success.to_numpy(), D.system_id.to_numpy()
    fold = np.empty(len(D), dtype=int)
    for i, (_, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(D)):
        fold[te] = i
    key = pd.MultiIndex.from_arrays([D.system_id, D.config_id])

    prior = np.full(len(D), np.nan)
    for f in range(5):
        tr, te = fold != f, fold == f
        rate = D.loc[tr].groupby("system_id").success.mean()
        back = D.loc[tr].groupby("adsorbate").success.mean()
        prior[te] = (D.loc[te, "system_id"].map(rate)
                     .fillna(D.loc[te, "adsorbate"].map(back))
                     .fillna(float(D.loc[tr].success.mean()))).to_numpy()
    S = {"System prior": prior}
    sc = pd.read_csv(os.path.join(a.out, "catalysis_groupseen_scores.csv.gz"))
    for k in ("Logistic", "Random forest", "Gradient boosting"):
        S[k] = sc[k].to_numpy()
    for f in sorted(os.listdir(a.preds)):
        if f.endswith(".csv"):
            p = pd.read_csv(os.path.join(a.preds, f)).set_index(
                ["system_id", "config_id"]).energy.reindex(key)
            if p.notna().all():
                S[f[:-4]] = -p.to_numpy()
    print(f"{len(S)} predictors (prior, three learners, "
          f"{len(S) - 4} published checkpoints)")

    # ---------------- R1: exact tie expectation for the prior
    print("\nR1  the prior's screen: Monte Carlo against the exact "
          "hypergeometric expectation, per fold")
    rows = []
    for f in range(5):
        m = fold == f
        mc, _ = M.screen(y[m], prior[m], g[m], BUDGET,
                         np.random.default_rng(300 + f), draws=20)
        ex = exact_found(y[m], g[m])
        rows.append(dict(fold=f, monte_carlo=mc, exact=ex, difference=mc - ex))
        print(f"  fold {f}: Monte Carlo {mc:.6f}  exact {ex:.6f}  "
              f"difference {mc - ex:+.6f}")
    R1 = pd.DataFrame(rows)
    mc_mean, ex_mean = R1.monte_carlo.mean(), R1.exact.mean()
    print(f"  mean over folds: Monte Carlo {mc_mean:.6f}  exact {ex_mean:.6f}  "
          f"difference {mc_mean - ex_mean:+.6f}")
    PT = pd.read_csv(os.path.join(a.out, "catalysis_pretrained_summary.csv"),
                     index_col=0)
    pub = PT[PT.kind == "published"]
    n_lead = int((pub.pooled < PT.loc["System prior", "pooled"]).sum())
    n_mc = int((pub.found > PT.loc["System prior", "found"]).sum())
    n_ex = int((pub.found > ex_mean).sum())
    print(f"  published checkpoints the prior trails on successes per ten: "
          f"{n_mc} with the Monte Carlo value, {n_ex} with the exact one "
          f"(it leads all {n_lead} on pooled AUROC either way)")
    R1.to_csv(os.path.join(a.out, "audit_exact_ties.csv"), index=False)

    # ---------------- R2: other bootstrap seeds, and a Bonferroni family
    print(f"\nR2  the same comparisons under {a.seeds} bootstrap seeds "
          f"({a.boot} resamples each), prior minus each published checkpoint.\n"
          f"    The Bonferroni-adjusted interval over the family of comparisons "
          f"uses a normal\n    approximation, mean +/- z * bootstrap SD, because "
          f"its tails lie beyond what\n    {a.boot} resamples resolve as percentiles.")
    uniq, code = np.unique(g, return_inverse=True)
    idx_by = [np.where(code == i)[0] for i in range(len(uniq))]
    names = [k for k in S if k != "System prior" and k in pub.index]
    keep = ["System prior"] + names
    FAM = len(names)  # the family the manuscript reports
    alpha_bonf = 0.05 / FAM
    out = []
    for seed in range(2026, 2026 + a.seeds):
        rb = np.random.default_rng(seed)
        acc = {k: ([], []) for k in names}
        for _ in range(a.boot):
            pick = rb.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([idx_by[i] for i in pick])
            rep = np.concatenate([np.full(len(idx_by[i]), r)
                                  for r, i in enumerate(pick)])
            res = {}
            for f in range(5):
                m = fold[idx] == f
                yy, gg = y[idx][m], rep[m]
                for k in keep:
                    s = S[k][idx][m]
                    p, _, _, _ = M.decompose(yy, s, gg)
                    fd, _ = M.screen(yy, s, gg, BUDGET,
                                     np.random.default_rng(f), draws=5)
                    res.setdefault(k, ([], []))
                    res[k][0].append(p); res[k][1].append(fd)
            for k in names:
                acc[k][0].append(np.mean(res["System prior"][0])
                                 - np.mean(res[k][0]))
                acc[k][1].append(np.mean(res["System prior"][1])
                                 - np.mean(res[k][1]))
        for k in names:
            dp = np.array(acc[k][0]); df_ = np.array(acc[k][1])
            pp = float(PT.loc["System prior", "pooled"] - PT.loc[k, "pooled"])
            pf = float(PT.loc["System prior", "found"] - PT.loc[k, "found"])
            lo_p, hi_p = np.percentile(dp, [2.5, 97.5])
            lo_f, hi_f = np.percentile(df_, [2.5, 97.5])
            from scipy.stats import norm
            z = float(norm.ppf(1 - alpha_bonf / 2))
            blo_p, bhi_p = pp - z * dp.std(ddof=1), pp + z * dp.std(ddof=1)
            blo_f, bhi_f = pf - z * df_.std(ddof=1), pf + z * df_.std(ddof=1)
            inv = np.sign(pp) != np.sign(pf)
            out.append(dict(seed=seed, model=k, d_pooled=pp, d_found=pf,
                            inverts=inv,
                            resolved=bool(inv and lo_p * hi_p > 0
                                          and lo_f * hi_f > 0),
                            resolved_bonferroni=bool(inv and blo_p * bhi_p > 0
                                                     and blo_f * bhi_f > 0),
                            pooled_lo=lo_p, pooled_hi=hi_p,
                            found_lo=lo_f, found_hi=hi_f,
                            pooled_lo_bonf=blo_p, pooled_hi_bonf=bhi_p,
                            found_lo_bonf=blo_f, found_hi_bonf=bhi_f))
        s_ = [r for r in out if r["seed"] == seed]
        print(f"  seed {seed}: {sum(r['inverts'] for r in s_)} inversions of "
              f"{len(s_)} checkpoints, {sum(r['resolved'] for r in s_)} resolved, "
              f"{sum(r['resolved_bonferroni'] for r in s_)} resolved under a "
              f"Bonferroni correction over the family of {FAM}")
    R2 = pd.DataFrame(out)
    R2.to_csv(os.path.join(a.out, "audit_bootstrap_seeds.csv"), index=False)
    piv = R2.pivot_table(index="model", values=["resolved", "resolved_bonferroni"],
                         aggfunc="sum")
    print("\n  per checkpoint, seeds in which the verdict is resolved "
          f"(of {a.seeds}):")
    print(piv.to_string())
    print(f"\n  widest individual interval over seeds: pooled "
          f"{R2.pooled_lo.min():+.4f} to {R2.pooled_hi.max():+.4f}; per ten "
          f"{R2.found_lo.min():+.3f} to {R2.found_hi.max():+.3f}")


if __name__ == "__main__":
    main()
