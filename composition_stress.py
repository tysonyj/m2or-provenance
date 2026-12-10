"""Vary a test set's receptor composition and watch the model ranking move.

The decomposition says that a pooled AUC is a weighted average of a
within-receptor and a between-receptor term, with the weight $w$ fixed by the
test set rather than by any model. If that is right, then holding every model's
predictions fixed and changing only which receptors the test set contains should
be enough to move the pooled ranking.

This script does exactly that, on the saved predictions: for each fold it draws
random subsets of the fold's receptors, keeps every record of the drawn
receptors, and recomputes each model's pooled AUC and the subset's $w$. Nothing
is refitted and no prediction changes, so any movement is attributable to
composition alone. Sweeping the subset size sweeps $w$, and the crossover --- the
$w$ at which two models change places --- is read off the result rather than
assumed.

Usage:
    python composition_stress.py --preds preds_dir --task T1 --out outputs
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def w_of(y, rec):
    d = pd.DataFrame({"y": np.asarray(y).astype(int), "rec": np.asarray(rec)})
    g = d.groupby("rec").y.agg(["sum", "count"])
    P, N = g["sum"].values, (g["count"] - g["sum"]).values
    den = P.sum() * N.sum()
    return float((P * N).sum() / den) if den else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True,
                    help="directory of <task>__<fold>__<model>.npz files")
    ap.add_argument("--task", default="T1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=40,
                    help="random receptor subsets per fold per size")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # group the saved predictions by fold, so every model of a fold is scored on
    # exactly the same drawn subset
    byfold = {}
    for f in sorted(glob.glob(os.path.join(a.preds, "%s__*.npz" % a.task))):
        m = re.match(r"(.+?)__(.+)__(.+)\.npz$", os.path.basename(f))
        byfold.setdefault(m.group(2), {})[m.group(3)] = f
    if not byfold:
        raise SystemExit("no saved predictions for task %s in %s"
                         % (a.task, a.preds))
    print("folds: %d, models: %s"
          % (len(byfold), sorted(next(iter(byfold.values())))))

    rng = np.random.default_rng(a.seed)
    rows = []
    for fold, files in byfold.items():
        d0 = np.load(next(iter(files.values())), allow_pickle=True)
        rec_all = d0["rec"]
        y_all = d0["y"]
        receptors = np.unique(rec_all)
        # sizes spanning the whole range, log-spaced so the small end -- where w
        # is large and the interesting crossover sits -- is sampled densely
        sizes = sorted({int(round(v)) for v in
                        np.geomspace(2, max(2, len(receptors)), 14)})
        preds = {m: np.load(p, allow_pickle=True)["p"] for m, p in files.items()}
        for k in sizes:
            for _ in range(a.draws if k < len(receptors) else 1):
                keep = rng.choice(receptors, size=k, replace=False)
                mask = np.isin(rec_all, keep)
                ys, recs = y_all[mask], rec_all[mask]
                if ys.sum() < 5 or (len(ys) - ys.sum()) < 5:
                    continue
                row = dict(fold=fold, n_receptors=k, n_test=int(mask.sum()),
                           w=w_of(ys, recs))
                for m, p in preds.items():
                    row["auc_" + m] = roc_auc_score(ys, p[mask])
                rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "composition_stress_%s.csv" % a.task),
             index=False)

    cols = [c for c in D.columns if c.startswith("auc_")]
    # bin by w and report the mean AUC of each model in the bin, so the
    # crossover is read off measured resamples rather than extrapolated
    edges = [0, .01, .02, .05, .1, .2, .3, .5, .75, 1.01]
    D["bin"] = pd.cut(D.w, edges, right=False)
    tab = D.groupby("bin", observed=True)[cols + ["w"]].mean().join(
        D.groupby("bin", observed=True).size().rename("n"))
    pd.set_option("display.width", 200)
    print("\nmean pooled AUC by w, task %s (predictions fixed)" % a.task)
    print(tab.round(4).to_string())
    tab.round(6).to_csv(os.path.join(a.out, "composition_stress_%s_bins.csv"
                                     % a.task))

    summary = {}
    if "auc_ReceptorPrior" in cols:
        for m in cols:
            if m == "auc_ReceptorPrior":
                continue
            lead = tab["auc_ReceptorPrior"] - tab[m]
            sign = np.sign(lead.values)
            cross = None
            for i in range(1, len(sign)):
                if sign[i - 1] > 0 and sign[i] < 0:
                    cross = (float(tab["w"].values[i - 1]),
                             float(tab["w"].values[i]))
                    break
            summary[m] = dict(prior_leads_at_low_w=bool(sign[0] > 0),
                              crossover_w_between=cross)
        with open(os.path.join(a.out, "composition_stress_%s.json" % a.task),
                  "w") as f:
            json.dump(summary, f, indent=2)
        print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
