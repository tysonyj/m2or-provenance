#!/usr/bin/env python3
"""Amendment 2: published OC20 checkpoints added as predictors to candidate 1.

Reads one CSV per checkpoint (sid, system_id, config_id, energy), produced on the
authors' GPU by predict_oc20dense.py from the initial, unrelaxed placement, and
evaluates every checkpoint exactly as candidate 1 was evaluated under Amendment 1:
the same group-seen folds (KFold, 5, shuffled, seed 0, over the placements in the
order catalysis.load_oc20 returns them), the decomposition and screening computed
per test fold and averaged, the system prior as the chemistry-free reference, and
an inversion called resolved only when a cluster bootstrap over systems excludes
zero on both differences.

A lower predicted energy scores as more likely to reach the system's minimum.

Usage:  python3 catalysis_pretrained.py --preds DIR --out results
"""
import argparse, glob, itertools, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalysis as C
import materials as M

BUDGET = 10
N_BOOT = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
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

    S = {}
    for f in sorted(glob.glob(os.path.join(a.preds, "*.csv"))):
        name = os.path.basename(f)[:-4]
        p = pd.read_csv(f).set_index(["system_id", "config_id"]).energy
        e = p.reindex(key).to_numpy()
        if np.isnan(e).any():
            print(f"  [skipped] {name}: {int(np.isnan(e).sum())} placements unmatched")
            continue
        S[name] = -e
    print(f"{len(S)} checkpoints with a complete prediction set")

    prior = np.full(len(D), np.nan)
    for f in range(5):
        tr, te = fold != f, fold == f
        rate = D.loc[tr].groupby("system_id").success.mean()
        back = D.loc[tr].groupby("adsorbate").success.mean()
        prior[te] = (D.loc[te, "system_id"].map(rate)
                     .fillna(D.loc[te, "adsorbate"].map(back))
                     .fillna(float(D.loc[tr].success.mean()))).to_numpy()
    S["System prior"] = prior
    # the three prespecified learners, from candidate 1's saved scores
    sc = pd.read_csv(os.path.join(a.out, "catalysis_groupseen_scores.csv.gz"))
    assert (sc.system_id.to_numpy() == g).all() and (sc.fold.to_numpy() == fold).all()
    for k in ("Logistic", "Random forest", "Gradient boosting"):
        S[k] = sc[k].to_numpy()

    def per_fold(idx=None, rep=None, draws=20):
        if idx is None:
            idx, rep = np.arange(len(y)), g
        res = {k: dict(pooled=[], within=[], between=[], w=[], found=[]) for k in S}
        for f in range(5):
            m = fold[idx] == f
            yy, gg = y[idx][m], rep[m]
            for k in S:
                s = S[k][idx][m]
                p, wi, be, w = M.decompose(yy, s, gg)
                fd, _ = M.screen(yy, s, gg, BUDGET, np.random.default_rng(300 + f),
                                 draws=draws)
                for q, v in zip(("pooled", "within", "between", "w", "found"),
                                (p, wi, be, w, fd)):
                    res[k][q].append(v)
        return {k: {q: float(np.mean(v)) for q, v in d.items()} for k, d in res.items()}

    T = pd.DataFrame(per_fold()).T.sort_values("pooled", ascending=False)
    assert abs(T.loc["System prior", "within"] - 0.5) < 1e-12
    T["kind"] = ["prior" if n == "System prior" else
                 ("learner" if n in ("Logistic", "Random forest", "Gradient boosting")
                  else "published") for n in T.index]
    T.to_csv(os.path.join(a.out, "catalysis_pretrained_summary.csv"))
    print(T.to_string(float_format=lambda x: f"{x:.4f}"))

    pr = T.loc["System prior"]
    pub = T[T.kind == "published"]
    print(f"\nthe system prior's pooled AUROC exceeds {int((pub.pooled < pr.pooled).sum())} "
          f"of {len(pub)} published checkpoints; it recovers fewer positives than "
          f"{int((pub.found > pr.found).sum())} of them")
    names = list(T.index)
    inv = [(i, j) for i, j in itertools.combinations(names, 2)
           if (T.loc[i, "pooled"] - T.loc[j, "pooled"])
           * (T.loc[i, "found"] - T.loc[j, "found"]) < 0]
    print(f"pairs ordered oppositely by pooled AUROC and positives per ten: "
          f"{len(inv)} of {len(names)*(len(names)-1)//2}")
    top, best = T.index[0], T.found.idxmax()
    print(f"pooled leader {top}; best screener {best}")

    # cluster bootstrap for every inverting pair that involves the system prior,
    # plus the top-rank pair if the leaders differ
    todo = [(i, j) for i, j in inv if "System prior" in (i, j)]
    if top != best:
        todo.append((top, best))
    todo = list(dict.fromkeys(todo))
    rows = []
    if todo:
        uniq, code = np.unique(g, return_inverse=True)
        idx_by = [np.where(code == i)[0] for i in range(len(uniq))]
        rb = np.random.default_rng(2026)
        acc = {pr_: ([], []) for pr_ in todo}
        keep = sorted({k for pr_ in todo for k in pr_})
        full = S
        for b in range(N_BOOT):
            pick = rb.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([idx_by[i] for i in pick])
            rep = np.concatenate([np.full(len(idx_by[i]), r) for r, i in enumerate(pick)])
            res = {}
            for f in range(5):
                m = fold[idx] == f
                yy, gg = y[idx][m], rep[m]
                for k in keep:
                    s = full[k][idx][m]
                    p, _, _, _ = M.decompose(yy, s, gg)
                    fd, _ = M.screen(yy, s, gg, BUDGET, np.random.default_rng(f), draws=5)
                    res.setdefault(k, ([], []))
                    res[k][0].append(p); res[k][1].append(fd)
            for i, j in todo:
                acc[(i, j)][0].append(np.mean(res[i][0]) - np.mean(res[j][0]))
                acc[(i, j)][1].append(np.mean(res[i][1]) - np.mean(res[j][1]))
        for (i, j), (dp, df_) in acc.items():
            dp, df_ = np.array(dp), np.array(df_)
            lp, hp = np.percentile(dp, [2.5, 97.5]); lf, hf = np.percentile(df_, [2.5, 97.5])
            # the difference is the one between the point estimates; the
            # bootstrap gives its interval, and its mean is kept beside it
            pp = float(T.loc[i, "pooled"] - T.loc[j, "pooled"])
            pf = float(T.loc[i, "found"] - T.loc[j, "found"])
            ok = lp * hp > 0 and lf * hf > 0 and np.sign(pp) != np.sign(pf)
            rows.append(dict(a=i, b=j, d_pooled=pp, pooled_lo=lp, pooled_hi=hp,
                             d_found=pf, found_lo=lf, found_hi=hf, resolved=ok,
                             boot_mean_pooled=dp.mean(), boot_mean_found=df_.mean()))
            print(f"  {i} vs {j}: pooled {pp:+.4f} [{lp:+.4f}, {hp:+.4f}], "
                  f"pos/10 {pf:+.3f} [{lf:+.3f}, {hf:+.3f}]  "
                  f"{'RESOLVED' if ok else 'near-tie'}")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "catalysis_pretrained_inversions.csv"),
                              index=False)


if __name__ == "__main__":
    main()
