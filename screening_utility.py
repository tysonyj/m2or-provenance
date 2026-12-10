"""Does the model a pooled AUROC picks also win the screen it is picked for?

A pooled AUROC ranks every record of a test fold against every other. A screen
does not: it takes one receptor and asks which of the molecules available for it
to test first. The two are different questions, and the decomposition says the
pooled number is mostly an answer to a third one. This script measures the
difference in the terms a screen is actually run in, from the saved predictions,
so nothing is refitted.

For each receptor of each test fold that carries at least one positive and at
least ten records, the receptor's own molecules are ranked by each model's score
and scored with:

  precision@k   the share of the top k that are active, for k = 5 and 10
  recall@k      the share of that receptor's actives found in the top k
  EF@f          enrichment over the receptor's own prevalence in the top f
  hits@budget   actives found when a fixed number of assays is spent on the
                receptor, summed over receptors -- what a screening budget buys

Ties are broken by the mean rank of the tied block, which is the expectation
over random orderings of the tie. This matters: the receptor prior assigns one
score to every molecule of a receptor, so all of its molecules are tied and it
can only achieve chance enrichment however high its pooled AUROC. That is the
point of the comparison, not an artefact of it.

Usage:
    python screening_utility.py --preds preds_dir --task T1 --out outputs
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def topk_mask(p, k, rng):
    """Indices of the k best-scoring records, ties broken at random."""
    jitter = rng.random(len(p))
    order = np.lexsort((jitter, -p))
    return order[:k]


def screen_one(y, p, rng, ks=(5, 10), fracs=(0.01, 0.05, 0.10)):
    n, npos = len(y), int(y.sum())
    prev = npos / n
    out = {}
    for k in ks:
        if n >= k:
            sel = topk_mask(p, k, rng)
            out["precision_at_%d" % k] = float(y[sel].mean())
            out["recall_at_%d" % k] = float(y[sel].sum() / npos)
        else:
            out["precision_at_%d" % k] = np.nan
            out["recall_at_%d" % k] = np.nan
    for f in fracs:
        k = max(1, int(round(f * n)))
        sel = topk_mask(p, k, rng)
        out["ef_%d" % int(f * 100)] = float(y[sel].mean() / prev) if prev else np.nan
    out["n"] = n
    out["n_pos"] = npos
    out["prevalence"] = prev
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--task", default="T1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-records", type=int, default=10)
    ap.add_argument("--budget", type=int, default=10,
                    help="assays spent per receptor for the budget comparison")
    ap.add_argument("--bench",
                    help="benchmark directory; given, the records are mapped "
                         "back so a molecule measured by several sources can be "
                         "collapsed to one screening candidate")
    ap.add_argument("--unique-molecules", action="store_true",
                    help="collapse repeated measurements of one molecule against "
                         "one receptor into a single candidate: the label is the "
                         "majority call over its records and the score their mean")
    ap.add_argument("--repeats", type=int, default=20,
                    help="random tie-breaks averaged per receptor")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    byfold = {}
    for f in sorted(glob.glob(os.path.join(a.preds, "%s__*.npz" % a.task))):
        m = re.match(r"(.+?)__(.+)__(.+)\.npz$", os.path.basename(f))
        byfold.setdefault(m.group(2), {})[m.group(3)] = f
    if not byfold:
        raise SystemExit("no predictions for %s in %s" % (a.task, a.preds))

    mol_of = None
    if a.unique_molecules:
        if not a.bench:
            raise SystemExit("--unique-molecules needs --bench")
        import pandas as _pd
        Rr = _pd.read_csv(os.path.join(a.bench, "records.csv"))
        fo = _pd.read_csv(os.path.join(a.bench, "folds_%s.csv" % a.task))
        key = Rr.set_index("record_id").ikey
        recc = Rr.set_index("record_id").rec
        mol_of = {}
        for fo_name, gg in fo.groupby("fold"):
            mol_of[str(fo_name).replace("/", "_")] = (
                key.loc[gg.record_id].values, recc.loc[gg.record_id].values)

    rng = np.random.default_rng(a.seed)
    rows = []
    for fold, files in byfold.items():
        d0 = np.load(next(iter(files.values())), allow_pickle=True)
        rec, y_all = d0["rec"], d0["y"]
        preds = {m: np.load(p, allow_pickle=True)["p"] for m, p in files.items()}
        mols = None
        if mol_of is not None:
            mols, rec_chk = mol_of[fold]
            # the saved arrays follow the fold table's record order; verify
            assert len(mols) == len(rec) and (rec_chk == rec).all(), fold
        for r in np.unique(rec):
            mask = rec == r
            y = y_all[mask].astype(int)
            pr = {m: p[mask] for m, p in preds.items()}
            if mols is not None:
                # one candidate per molecule: majority call, mean score
                mm = mols[mask]
                order = np.unique(mm)
                idx = {v: np.where(mm == v)[0] for v in order}
                y = np.array([int(round(y[i].mean())) for v, i in idx.items()])
                pr = {m: np.array([v2[i].mean() for _, i in idx.items()])
                      for m, v2 in pr.items()}
            if len(y) < a.min_records or y.sum() < 1 or y.sum() == len(y):
                continue
            for mname, p in pr.items():
                reps = [screen_one(y, p, rng) for _ in range(a.repeats)]
                agg = {k: float(np.mean([x[k] for x in reps]))
                       for k in reps[0] if k not in ("n", "n_pos", "prevalence")}
                k = min(a.budget, len(y))
                hits = np.mean([y[topk_mask(p, k, rng)].sum()
                                for _ in range(a.repeats)])
                rows.append(dict(fold=fold, receptor=str(r), model=mname,
                                 n=int(len(y)), n_pos=int(y.sum()),
                                 prevalence=float(y.mean()),
                                 hits_at_budget=float(hits), **agg))
        print("  %s %s done" % (a.task, str(fold)[:26]), flush=True)

    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "screening_%s.csv" % a.task), index=False)

    metrics = ["precision_at_5", "precision_at_10", "recall_at_10",
               "ef_1", "ef_5", "ef_10", "hits_at_budget"]
    # Receptors recur across folds, so the independent unit is the fold: average
    # within a fold first, then over folds, and report the spread over folds.
    perfold = D.groupby(["model", "fold"])[metrics].mean().reset_index()
    tab = perfold.groupby("model")[metrics].agg(["mean", "std"])
    pd.set_option("display.width", 220)
    print("\nper-receptor screening, task %s "
          "(fold means, then mean and SD over folds)" % a.task)
    print(tab.round(3).to_string())
    tab.round(6).to_csv(os.path.join(a.out, "screening_%s_summary.csv" % a.task))

    summary = {m: {k: round(float(perfold[perfold.model == m][k].mean()), 4)
                   for k in metrics} for m in sorted(D.model.unique())}
    summary["_receptors_scored"] = int(D.groupby("model").size().iloc[0])
    summary["_folds"] = int(D.fold.nunique())
    with open(os.path.join(a.out, "screening_%s.json" % a.task), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
