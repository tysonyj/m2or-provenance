"""Report w, the share of a fold's scored pairs that share a receptor.

w is the weight the pooled AUC puts on the within-receptor question. It is a
property of the test set alone -- its receptor composition and its labels -- so
it needs no model, no predictions and no refitting:

    w = sum_r P_r N_r / (sum_r P_r)(sum_r N_r)

for P_r and N_r the positives and negatives of receptor r in the test fold.
Running this on two benchmarks answers whether a difference in their results can
be attributed to the benchmarks weighting the two questions differently, which
is the structural part of the comparison and the part that can be settled
without re-running anything.

Usage:
    python pair_weight.py --bench bench_out --label M2OR [--bench ... --label ...]
"""
import argparse
import os

import numpy as np
import pandas as pd


def w_of(y, rec):
    """Share of positive-negative pairs whose two records share a receptor."""
    d = pd.DataFrame({"y": np.asarray(y).astype(int), "rec": np.asarray(rec)})
    g = d.groupby("rec").y.agg(["sum", "count"])
    P, N = g["sum"].values, (g["count"] - g["sum"]).values
    denom = P.sum() * N.sum()
    return float((P * N).sum() / denom) if denom else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="append", required=True)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--folds", action="append", default=None,
                    help="optional per-bench csv listing the T2 folds actually "
                         "scored, one fold name per row under a 'fold' column. "
                         "It restricts T2 only: the ChEMBL run scores a sample "
                         "of its 260 eligible documents but all of its T1 and "
                         "T3 folds, and applying the sample to every task "
                         "silently dropped those.")
    ap.add_argument("--min-test", type=int, default=30)
    ap.add_argument("--min-pos", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()

    rows = []
    for i, (bench, label) in enumerate(zip(a.bench, a.label)):
        R = pd.read_csv(os.path.join(bench, "records.csv")).set_index("record_id")
        keep = None
        if a.folds and i < len(a.folds) and a.folds[i]:
            keep = set(pd.read_csv(a.folds[i]).fold.astype(str))
        for task in ("T1", "T2", "T3"):
            p = os.path.join(bench, "folds_%s.csv" % task)
            if not os.path.exists(p):
                continue
            folds = pd.read_csv(p)
            for fold, g in folds.groupby("fold"):
                if task == "T2" and keep is not None and str(fold) not in keep:
                    continue
                sub = R.loc[g.record_id]
                # the harness's own scoring threshold, so the folds counted
                # here are the folds the benchmark reports
                if (len(sub) < a.min_test or sub.y.nunique() < 2
                        or sub.y.sum() < a.min_pos):
                    continue
                rows.append(dict(dataset=label, task=task, fold=fold,
                                 n_test=len(sub), n_pos=int(sub.y.sum()),
                                 n_receptors=int(sub.rec.nunique()),
                                 w=w_of(sub.y.values, sub.rec.values)))
    D = pd.DataFrame(rows)
    if a.out:
        D.to_csv(a.out, index=False)

    print("%-6s %-4s %6s %8s %8s %8s %10s" % ("data", "task", "folds", "mean w",
                                              "min w", "max w", "med recs"))
    for (ds, task), s in D.groupby(["dataset", "task"], sort=False):
        print("%-6s %-4s %6d %8.4f %8.4f %8.4f %10.0f"
              % (ds, task, len(s), s.w.mean(), s.w.min(), s.w.max(),
                 s.n_receptors.median()))


if __name__ == "__main__":
    main()
