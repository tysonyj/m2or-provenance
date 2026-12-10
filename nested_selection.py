"""A nested selection check with the outer test fold excluded from every fit.

An earlier version of this check selected on the released per-fold results. That
was not nested: the prediction for a selection fold came from a model trained on
the other four folds of the repeat, which include the outer test fold, so the
outer fold's labels reached the selection through the models being compared. In a
paper about leakage that is not a defensible shortcut.

Here the outer fold is excluded from everything used to choose a model. For an
outer fold f of repeat r, the inner loop runs over the remaining four folds of r:
each inner fold i is scored by a model trained on r's folds minus {f, i}, so f
appears in no inner training set and no inner test set. A model is then chosen by
the mean inner score under two rules -- pooled AUROC and within-receptor AUROC --
and the chosen models are evaluated on f. The outer predictions are the released
ones, which are already leak-free with respect to f: f was never in the training
set of the model that predicted it.

Training sets depend on the unordered pair {f, i}, so the fits are shared across
outer folds: 10 per repeat, 50 in all, times three learners. The receptor prior
needs no fitting.

Usage:
    python nested_selection.py --bench bench_out --screening screening_T1.csv \
        --out outputs
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import run_benchmark as rb
from within_receptor import decompose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--screening", required=True,
                    help="per-receptor screening results for the outer folds")
    ap.add_argument("--task", default="T1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", default="hits_at_budget,precision_at_5,ef_5")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mets = a.metrics.split(",")

    R = pd.read_csv(os.path.join(a.bench, "records.csv"))
    folds = pd.read_csv(os.path.join(a.bench, "folds_%s.csv" % a.task))
    X = rb.featurise(R)
    y = R.y.values
    pos_of = {r: i for i, r in enumerate(R.record_id)}
    idx_of = {f: np.array([pos_of[r] for r in g.record_id])
              for f, g in folds.groupby("fold")}
    repeats = {}
    for f in idx_of:
        repeats.setdefault(f.split("-")[0], []).append(f)
    for r in repeats:
        repeats[r] = sorted(repeats[r])

    cache_path = os.path.join(a.out, "inner_scores_%s.csv" % a.task)
    if os.path.exists(cache_path):
        inner = pd.read_csv(cache_path)
        print("inner scores loaded from cache (%d rows)" % len(inner))
    else:
        rows = []
        for rep, fl in repeats.items():
            for f, i in itertools.permutations(fl, 2):
                tr_folds = [g for g in fl if g not in (f, i)]
                tr = np.concatenate([idx_of[g] for g in tr_folds])
                te = idx_of[i]
                if len(np.unique(y[te])) < 2:
                    continue
                # T1 labels are the training-fold pair consensus, as in the
                # harness; the consensus is rebuilt from this inner training
                # set alone so the outer fold never contributes a label either
                cons = pd.Series(y[tr], index=R.key.values[tr]).groupby(level=0).mean()
                ytr = (pd.Series(R.key.values[tr]).map(cons).values > 0.5).astype(int)
                for name, mk in rb.reference_models().items():
                    if mk == "prior":
                        rate = pd.Series(ytr, index=R.rec.values[tr]).groupby(level=0).mean()
                        p = np.array([rate.get(q, ytr.mean())
                                      for q in R.rec.values[te]])
                    else:
                        m = mk()
                        m.fit(X[tr], ytr)
                        p = m.predict_proba(X[te])[:, 1]
                    d = decompose(y[te], p, R.rec.values[te])
                    rows.append(dict(repeat=rep, outer=f, inner=i, model=name,
                                     auc_pooled=d["auc_pooled"],
                                     auc_within=d["auc_within"]))
                print("  outer %-14s inner %-14s done" % (f, i), flush=True)
        inner = pd.DataFrame(rows)
        inner.to_csv(cache_path, index=False)

    S = pd.read_csv(a.screening)
    S = S.groupby(["model", "fold"])[mets].mean().reset_index()

    out = []
    for f, g in inner.groupby("outer"):
        pick = {}
        for rule, col in (("pooled", "auc_pooled"), ("within", "auc_within")):
            pick[rule] = g.groupby("model")[col].mean().idxmax()
        row = dict(fold=f, repeat=f.split("-")[0],
                   pick_pooled=pick["pooled"], pick_within=pick["within"])
        for rule in ("pooled", "within"):
            got = S[(S.fold == f) & (S.model == pick[rule])]
            for m in mets:
                row["%s_%s" % (rule, m)] = (float(got[m].iloc[0])
                                            if len(got) else np.nan)
        out.append(row)
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(a.out, "nested_selection_%s.csv" % a.task), index=False)

    print("\nouter folds: %d" % len(O))
    print(pd.crosstab(O.pick_pooled, O.pick_within).to_string())
    summary = {}
    print("\nscreening on the held-out outer fold, by selection rule")
    for m in mets:
        pw, ww = O["pooled_" + m], O["within_" + m]
        d = (ww - pw).dropna()
        g2 = d.groupby(O.loc[d.index, "repeat"]).mean()
        t = stats.ttest_1samp(g2, 0) if len(g2) > 1 else None
        ci = (stats.t.interval(0.95, len(g2) - 1, loc=g2.mean(),
                               scale=g2.std(ddof=1) / np.sqrt(len(g2)))
              if len(g2) > 1 else (np.nan, np.nan))
        summary[m] = dict(pooled_rule=round(float(pw.mean()), 4),
                          within_rule=round(float(ww.mean()), 4),
                          gain=round(float(d.mean()), 4),
                          ci95=[round(float(ci[0]), 4), round(float(ci[1]), 4)],
                          p=round(float(t.pvalue), 4) if t else None,
                          folds_within_better=int((d > 0).sum()),
                          folds=int(len(d)))
        print("  %-16s pooled %.4f  within %.4f  gain %+.4f  p=%s  (%d/%d)"
              % (m, pw.mean(), ww.mean(), d.mean(),
                 ("%.4f" % t.pvalue) if t else "n/a", (d > 0).sum(), len(d)))
    with open(os.path.join(a.out, "nested_selection_%s.json" % a.task), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
