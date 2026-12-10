"""Does the metric you select on change the screen you get?

Showing that two metrics disagree is not the same as showing that selecting on
one of them costs anything, because a selection rule is evaluated on data it did
not see. This script runs the nested version. Within each repeated scaffold
split, each of its five folds is held out in turn; the model is chosen on the
mean of the other four folds, once by pooled AUROC and once by within-receptor
AUROC, and the two chosen models are then scored on the held-out fold by what a
screener would get. Nothing is refitted: the selection and the evaluation both
read the released per-fold results and predictions.

Usage:
    python model_selection.py --decomp within_receptor.csv \
        --screening screening_T1.csv --out outputs
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decomp", required=True,
                    help="within_receptor.csv: per-fold pooled and within AUC")
    ap.add_argument("--screening", required=True,
                    help="screening_<task>.csv: per-receptor screening results")
    ap.add_argument("--task", default="T1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", default="hits_at_budget,precision_at_5,ef_5")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mets = a.metrics.split(",")

    D = pd.read_csv(a.decomp)
    D = D[D.task == a.task]
    S = pd.read_csv(a.screening)
    # one screening value per fold and model: receptors recur, so average first
    S = S.groupby(["model", "fold"])[mets].mean().reset_index()

    folds = sorted(set(D.fold) & set(S.fold))
    repeat_of = {f: f.split("-")[0] for f in folds}
    rows = []
    for held in folds:
        sel = [f for f in folds if f != held
               and repeat_of[f] == repeat_of[held]]
        if not sel:
            continue
        d = D[D.fold.isin(sel)]
        pick = {}
        for rule, col in (("pooled", "auc_pooled"), ("within", "auc_within")):
            mu = d.groupby("model")[col].mean()
            pick[rule] = mu.idxmax()
        row = dict(fold=held, repeat=repeat_of[held],
                   pick_pooled=pick["pooled"], pick_within=pick["within"])
        for rule in ("pooled", "within"):
            got = S[(S.fold == held) & (S.model == pick[rule])]
            for m in mets:
                row["%s_%s" % (rule, m)] = (float(got[m].iloc[0])
                                            if len(got) else np.nan)
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "model_selection_%s.csv" % a.task), index=False)

    print("outer folds: %d" % len(R))
    print("\nmodel chosen by each rule, over the outer folds")
    print(pd.crosstab(R.pick_pooled, R.pick_within).to_string())

    summary = {}
    print("\nscreening on the held-out fold, by selection rule")
    for m in mets:
        pw, ww = R["pooled_" + m], R["within_" + m]
        d = (ww - pw).dropna()
        # the repeat is the independent unit, as elsewhere in this paper
        g = d.groupby(R.loc[d.index, "repeat"]).mean()
        t = stats.ttest_1samp(g, 0) if len(g) > 1 else None
        ci = (stats.t.interval(0.95, len(g) - 1, loc=g.mean(),
                               scale=g.std(ddof=1) / np.sqrt(len(g)))
              if len(g) > 1 else (np.nan, np.nan))
        summary[m] = dict(pooled_rule=round(float(pw.mean()), 4),
                          within_rule=round(float(ww.mean()), 4),
                          gain=round(float(d.mean()), 4),
                          ci95=[round(float(ci[0]), 4), round(float(ci[1]), 4)],
                          p=round(float(t.pvalue), 4) if t else None,
                          folds_within_better=int((d > 0).sum()),
                          folds=int(len(d)))
        print("  %-16s pooled rule %.4f   within rule %.4f   gain %+.4f  "
              "p=%s  (within better in %d/%d)"
              % (m, pw.mean(), ww.mean(), d.mean(),
                 ("%.4f" % t.pvalue) if t else "n/a", (d > 0).sum(), len(d)))
    with open(os.path.join(a.out, "model_selection_%s.json" % a.task), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
