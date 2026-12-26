#!/usr/bin/env python3
"""Amendment 3: does the OC20-Dense result hold after ML relaxation?

Scores the sampled systems' placements by minus the ML-relaxed energy
(gpu/relax_oc20dense.py) for two checkpoints, beside the same checkpoints'
single-point scores (Amendment 2), the system prior and the three learners, with
the folds, per-fold evaluation, screening budget and cluster bootstrap of
catalysis_pretrained.py restricted to the sampled systems.

Usage: python3 catalysis_relaxed.py --relax DIR --preds DIR [--anomaly CSV] --out results
"""
import argparse, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalysis as C
import materials as M

BUDGET, N_BOOT = 10, 1000
CKPTS = ["GemNet-OC-S2EF-OC20-All+MD", "EquiformerV2-31M-S2EF-OC20-All+MD"]
SHORT = {"GemNet-OC-S2EF-OC20-All+MD": "GemNet-OC", "EquiformerV2-31M-S2EF-OC20-All+MD": "EqV2-31M"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relax", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--anomaly", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=os.path.join(
        os.environ.get("CS_WORKDIR", "."), ".cache", "oc20"))
    a = ap.parse_args()
    from sklearn.model_selection import KFold

    D = C.add_bulk_composition(C.load_oc20(a.cache), a.cache)
    y, g = D.success.to_numpy(), D.system_id.to_numpy()
    fold = np.empty(len(D), dtype=int)
    for i, (_, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(D)):
        fold[te] = i
    key = pd.MultiIndex.from_arrays([D.system_id, D.config_id])

    # the prespecified sample: the same rule as relax_oc20dense.py
    nsys = int(open(os.path.join(a.relax, "NSYS.txt")).read())
    systems = sorted(D.system_id.unique())
    perm = np.random.default_rng(20261212).permutation(len(systems))
    chosen = {systems[i] for i in perm[:nsys]}
    idx = np.where(np.isin(g, list(chosen)))[0]
    print(f"sample: {nsys} systems, {len(idx)} placements, "
          f"{int(y[idx].sum())} successes")

    S, conv = {}, {}
    for ck in CKPTS:
        r = pd.read_csv(os.path.join(a.relax, ck + ".csv"))
        assert r.sid.is_unique and len(r) == len(idx), (ck, len(r))
        r = r.set_index(["system_id", "config_id"])
        e = r.energy_relaxed.reindex(key).to_numpy()
        assert np.isfinite(e[idx]).all() and np.isnan(np.delete(e, idx)).all()
        S[SHORT[ck] + " relaxed"] = -e
        conv[ck] = int(r.converged.sum())
        fp = os.path.join(a.preds, ck + ".csv")
        if os.path.exists(fp):
            p = pd.read_csv(fp).set_index(
                ["system_id", "config_id"]).energy.reindex(key).to_numpy()
            S[SHORT[ck] + " single-point"] = -p
        else:
            print(f"  [pending] {ck}: no single-point predictions yet")
        print(f"{ck}: {conv[ck]} of {len(r)} converged at <=0.02 eV/A within 300 steps")
    if a.anomaly:
        an = pd.read_csv(a.anomaly)
        for ck in CKPTS:
            q = an[an.model == ck].set_index(["system_id", "config_id"])
            flag = q.anomaly.reindex(key).to_numpy()
            s = S[SHORT[ck] + " relaxed"].copy()
            print(f"{ck}: anomalies {int(np.nansum(flag[idx]))} "
                  f"(dissociation {int(q.dissociated.sum())}, desorption "
                  f"{int(q.desorbed.sum())}, surface change {int(q.surface_changed.sum())})")
            low = np.nanmin(s[idx]) - 1.0
            s[idx] = np.where(flag[idx] == 1, low, s[idx])
            S[SHORT[ck] + " relaxed, anomalies last"] = s

    prior = np.full(len(D), np.nan)
    for f in range(5):
        tr, te = fold != f, fold == f
        rate = D.loc[tr].groupby("system_id").success.mean()
        back = D.loc[tr].groupby("adsorbate").success.mean()
        prior[te] = (D.loc[te, "system_id"].map(rate)
                     .fillna(D.loc[te, "adsorbate"].map(back))
                     .fillna(float(D.loc[tr].success.mean()))).to_numpy()
    S["System prior"] = prior
    sc = pd.read_csv(os.path.join(a.out, "catalysis_groupseen_scores.csv.gz"))
    assert (sc.system_id.to_numpy() == g).all() and (sc.fold.to_numpy() == fold).all()
    for k in ("Logistic", "Random forest", "Gradient boosting"):
        S[k] = sc[k].to_numpy()

    def evaluate(sel, rep, names, draws, seed0):
        out = {k: dict(pooled=[], within=[], w=[], found=[]) for k in names}
        for f in range(5):
            m = fold[sel] == f
            yy, gg = y[sel][m], rep[m]
            for k in names:
                s = S[k][sel][m]
                p, wi, _, w = M.decompose(yy, s, gg)
                fd, _ = M.screen(yy, s, gg, BUDGET, np.random.default_rng(seed0 + f),
                                 draws=draws)
                for q, v in zip(("pooled", "within", "w", "found"), (p, wi, w, fd)):
                    out[k][q].append(v)
        return {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in out.items()}

    names = list(S)
    T = pd.DataFrame(evaluate(idx, g[idx], names, 20, 300)).T.sort_values(
        "pooled", ascending=False)
    assert abs(T.loc["System prior", "within"] - 0.5) < 1e-12
    T.to_csv(os.path.join(a.out, "catalysis_relaxed_summary.csv"))
    print(T.to_string(float_format=lambda x: f"{x:.4f}"))

    # cluster bootstrap over the sampled systems
    pairs = []
    for ck in CKPTS:
        sh = SHORT[ck]
        pairs.append(("System prior", sh + " relaxed"))
        if sh + " single-point" in S:
            pairs.append((sh + " relaxed", sh + " single-point"))
        if a.anomaly:
            pairs.append(("System prior", sh + " relaxed, anomalies last"))
    keep = sorted({k for p in pairs for k in p})
    uniq = np.array(sorted(chosen))
    idx_by = [idx[g[idx] == u] for u in uniq]
    rb = np.random.default_rng(2026)
    acc = {p: {q: [] for q in ("pooled", "within", "found")} for p in pairs}
    for b in range(N_BOOT):
        pick = rb.integers(0, len(uniq), len(uniq))
        sel = np.concatenate([idx_by[i] for i in pick])
        rep = np.concatenate([np.full(len(idx_by[i]), r) for r, i in enumerate(pick)])
        res = evaluate(sel, rep, keep, 5, 0)
        for i, j in pairs:
            for q in ("pooled", "within", "found"):
                acc[(i, j)][q].append(res[i][q] - res[j][q])
    rows = []
    print()
    for (i, j), d in acc.items():
        row = dict(a=i, b=j)
        for q in ("pooled", "within", "found"):
            v = np.array(d[q]); lo, hi = np.percentile(v, [2.5, 97.5])
            row.update({f"d_{q}": T.loc[i, q] - T.loc[j, q], f"{q}_lo": lo, f"{q}_hi": hi})
        if j.endswith("single-point"):
            dd = np.array(d["within"]) - np.array(d["pooled"])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            row.update(D_within_minus_pooled=row["d_within"] - row["d_pooled"],
                       D_lo=lo, D_hi=hi,
                       ratio_point=row["d_within"] / row["d_pooled"])
        if i == "System prior":
            dp, df_ = row["d_pooled"], row["d_found"]
            ex_p = row["pooled_lo"] * row["pooled_hi"] > 0
            ex_f = row["found_lo"] * row["found_hi"] > 0
            if dp * df_ < 0:
                row["verdict"] = ("inversion resolved" if ex_p and ex_f else "unresolved")
            else:
                row["verdict"] = "no inversion"
        else:
            row["verdict"] = ""
        rows.append(row)
        print(f"  {i} minus {j}: pooled {row['d_pooled']:+.4f} [{row['pooled_lo']:+.4f}, "
              f"{row['pooled_hi']:+.4f}], within {row['d_within']:+.4f} "
              f"[{row['within_lo']:+.4f}, {row['within_hi']:+.4f}], pos/10 "
              f"{row['d_found']:+.3f} [{row['found_lo']:+.3f}, {row['found_hi']:+.3f}]  "
              f"{row['verdict']}")
        if "D_lo" in row:
            print(f"      D = dWithin - dPooled {row['D_within_minus_pooled']:+.4f} "
                  f"[{row['D_lo']:+.4f}, {row['D_hi']:+.4f}]; point ratio "
                  f"{row['ratio_point']:.1f} (denominator interval includes zero: "
                  f"{row['pooled_lo'] * row['pooled_hi'] <= 0})")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "catalysis_relaxed_boot.csv"), index=False)

    # AdsorbML-style system-level metrics on whole systems (no folds: the
    # published checkpoints were not trained here).  The system prior is constant
    # within a system in expectation, so it is scored as a random order.
    E = D.energy.to_numpy(); emin = D.e_min.to_numpy()
    rng = np.random.default_rng(7)
    sub = [k for k in S if k != "System prior"]
    KS = (1, 5, 10)
    per = {k: {kk: [] for kk in KS} for k in sub + ["Random within system"]}
    reg = {k: {kk: [] for kk in KS} for k in per}
    for u in uniq:
        ii = idx[g[idx] == u]
        for k in per:
            vals_s, vals_r = {kk: [] for kk in KS}, {kk: [] for kk in KS}
            for t in range(200):
                tie = rng.random(len(ii))
                sc = np.zeros(len(ii)) if k == "Random within system" else S[k][ii]
                order = np.lexsort((tie, -sc))
                for kk in KS:
                    top = ii[order[:kk]]
                    vals_s[kk].append(y[top].max())
                    vals_r[kk].append(E[top].min() - emin[top[0]])
                if k != "Random within system" and len(np.unique(S[k][ii])) == len(ii):
                    break
            for kk in KS:
                per[k][kk].append(np.mean(vals_s[kk])); reg[k][kk].append(np.mean(vals_r[kk]))
    out = []
    for k in per:
        for kk in KS:
            sa, ra = np.array(per[k][kk]), np.array(reg[k][kk])
            bs = [rb.integers(0, len(sa), len(sa)) for _ in range(N_BOOT)]
            s_ci = np.percentile([sa[b].mean() for b in bs], [2.5, 97.5])
            r_ci = np.percentile([ra[b].mean() for b in bs], [2.5, 97.5])
            out.append(dict(predictor=k, k=kk, success_at_k=sa.mean(), s_lo=s_ci[0],
                            s_hi=s_ci[1], regret_eV=ra.mean(), r_lo=r_ci[0], r_hi=r_ci[1]))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(a.out, "catalysis_relaxed_success_at_k.csv"), index=False)
    print("\nSuccess@k (share of systems whose top k holds a placement within 0.1 eV of the "
          "DFT minimum) and energy regret (eV above the minimum, best of top k):")
    print(O.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
