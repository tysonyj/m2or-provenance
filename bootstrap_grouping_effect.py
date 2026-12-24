"""How much does the cluster bootstrap's copy-grouping rule move the weight?

public_dti_bootstrap.py resamples test targets with replacement and enters a
target drawn twice as two screens, giving the copies distinct identifiers. The
supplement states that this changes the pair partition -- the within-target
mass becomes sum_r m_r P_r N_r instead of the sum_r m_r^2 P_r N_r that
preserving biological identity would give -- and did not estimate the size.
This estimates it.

Nothing is refitted and no model is run. The pair partition and w depend only
on each test record's target and label, so the weight is computed exactly under
both conventions. The two AUROC components need scores, and the released
DrugBAN test predictions supply them for one real model on each split.

Writes results/bootstrap_grouping_effect.csv.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED42 = "results/drugban/%s_random_seed42_test_predictions.csv"


def load(ds):
    f = SEED42 % ds
    d = pd.read_csv(f)
    return d["Protein"].values, d["Y"].values.astype(int), \
        d["y_score"].values.astype(float)


def decompose(tgt, y, p):
    """Pooled, within and between AUROC and w, for one grouping of records."""
    y = y.astype(bool)
    P, N = int(y.sum()), int((~y).sum())
    if P == 0 or N == 0:
        return np.nan, np.nan, np.nan, np.nan
    r = rankdata(p)
    pooled = (r[y].sum() - P * (P + 1) / 2) / (P * N)
    num = den = 0.0
    for t in np.unique(tgt):
        ix = np.where(tgt == t)[0]
        yy = y[ix]
        a, b = int(yy.sum()), int((~yy).sum())
        if a == 0 or b == 0:
            continue
        rr = rankdata(p[ix])
        num += (rr[yy].sum() - a * (a + 1) / 2)
        den += a * b
    M = P * N
    within = num / den if den else np.nan
    between = (pooled * M - num) / (M - den) if M > den else np.nan
    return pooled, within, between, den / M


def run(ds, replicates, seed):
    tgt, y, p = load(ds)
    names = np.array(sorted(set(tgt)))
    groups = {t: np.where(tgt == t)[0] for t in names}
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(replicates):
        pick = rng.integers(0, len(names), len(names))
        idx = np.concatenate([groups[names[i]] for i in pick])
        copy_lab = np.concatenate([np.full(len(groups[names[i]]), k)
                                   for k, i in enumerate(pick)])
        ident_lab = tgt[idx]
        yy, pp = y[idx], p[idx]
        c = decompose(copy_lab, yy, pp)
        v = decompose(ident_lab, yy, pp)
        rows.append(dict(dataset=ds, replicate=b,
                         pooled=c[0],
                         w_copy=c[3], w_identity=v[3],
                         within_copy=c[1], within_identity=v[1],
                         between_copy=c[2], between_identity=v[2],
                         pooled_identity=v[0],
                         distinct=len(set(pick))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/bootstrap_grouping_effect.csv")
    a = ap.parse_args()
    sets = [os.path.basename(f).split("_random")[0]
            for f in sorted(glob.glob(SEED42 % "*"))]
    out = []
    for ds in sets:
        D = run(ds, a.replicates, a.seed)
        out.append(D)
        m = D.mean(numeric_only=True)
        print("%-10s  w: copy %.6f  identity %.6f  (x%.2f)   "
              "within: %.4f vs %.4f   between: %.4f vs %.4f   "
              "pooled identical: %s"
              % (ds, m.w_copy, m.w_identity, m.w_identity / m.w_copy,
                 m.within_copy, m.within_identity,
                 m.between_copy, m.between_identity,
                 bool(np.allclose(D.pooled, D.pooled_identity))))
    pd.concat(out, ignore_index=True).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
