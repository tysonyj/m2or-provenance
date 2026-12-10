"""How far can a pooled AUROC move while the screen it implies is untouched?

Adding a constant to every score of one receptor leaves the ordering of that
receptor's molecules exactly as it was. Every within-receptor quantity is
therefore invariant: the within-receptor AUROC, precision@k, enrichment and the
actives a per-receptor assay budget recovers are all unchanged, to the last
decimal. The pooled AUROC is not, because the offsets move each receptor's whole
block of scores relative to the others.

This script applies that transformation to the released predictions and reports
the range of pooled AUROC compatible with a fixed screen. Three settings are
used, all with the within-receptor ordering untouched:

  actual   the predictions as released
  best     offsets that order receptors by their positive rate in the test fold,
           i.e. a model handed the between-receptor comparison for free
  worst    the same ordering reversed

best and worst are oracles, not models: they use test-fold labels and could not
be achieved prospectively. They are the bounds of what the pooled metric can
report for a model whose screening behaviour is held fixed, which is the point.

Usage:
    python score_offset.py --preds preds_dir --task T1 --out outputs
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from within_receptor import decompose


def offset_scores(p, rec, y, direction):
    """Shift each receptor's block of scores without reordering inside it."""
    out = np.array(p, dtype=float)
    rate = pd.Series(y).groupby(pd.Series(rec)).mean()
    # "best": the highest-prevalence receptor gets the largest offset, so the
    # between-receptor comparison is ordered correctly; "worst" reverses it.
    order = rate.sort_values(ascending=(direction == "best")).index
    # a stride wider than the within-receptor spread keeps blocks disjoint, so
    # the between-receptor comparison is decided entirely by the offsets
    span = float(np.ptp(out)) + 1e-9
    step = {r: i * (span + 1.0) for i, r in enumerate(order)}
    for r, s in step.items():
        out[rec == r] += s
    return out


def within_fingerprint(y, p, rec):
    """A quantity that must not change: the per-receptor rank vector."""
    key = []
    for r in np.unique(rec):
        m = rec == r
        key.append(tuple(np.argsort(np.argsort(p[m]))))
    return tuple(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--task", default="T1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for f in sorted(glob.glob(os.path.join(a.preds, "%s__*.npz" % a.task))):
        m = re.match(r"(.+?)__(.+)__(.+)\.npz$", os.path.basename(f))
        fold, model = m.group(2), m.group(3)
        d = np.load(f, allow_pickle=True)
        y, p, rec = d["y"].astype(int), d["p"].astype(float), d["rec"]
        base = decompose(y, p, rec)
        fp = within_fingerprint(y, p, rec)
        row = dict(task=a.task, fold=fold, model=model,
                   auc_actual=base["auc_pooled"],
                   within_actual=base["auc_within"])
        for direction in ("best", "worst"):
            q = offset_scores(p, rec, y, direction)
            # the invariant, asserted rather than asserted-to-be-true
            assert within_fingerprint(y, q, rec) == fp, (fold, model, direction)
            dd = decompose(y, q, rec)
            assert abs(dd["auc_within"] - base["auc_within"]) < 1e-9
            row["auc_" + direction] = roc_auc_score(y, q)
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "score_offset_%s.csv" % a.task), index=False)

    tab = D.groupby("model")[["auc_worst", "auc_actual", "auc_best",
                              "within_actual"]].mean()
    tab["range"] = tab.auc_best - tab.auc_worst
    print("mean over folds, task %s: pooled AUROC under per-receptor offsets\n"
          "(within-receptor ordering, and therefore every screening measure, "
          "identical in all three columns)" % a.task)
    print(tab.round(4).to_string())
    tab.round(6).to_csv(os.path.join(a.out, "score_offset_%s_summary.csv" % a.task))
    with open(os.path.join(a.out, "score_offset_%s.json" % a.task), "w") as f:
        json.dump({k: {c: round(float(v), 4) for c, v in r.items()}
                   for k, r in tab.iterrows()}, f, indent=2)


if __name__ == "__main__":
    main()
