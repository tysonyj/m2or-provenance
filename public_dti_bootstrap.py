#!/usr/bin/env python3
"""Cluster bootstrap over targets for the public-benchmark comparisons.

Two sources of variation are kept apart. The seed sweep
(public_dti_seed_sweep.py, public_dti_families.py) varies the training draw on
one fixed test set. This script varies the test set instead: the eligible
screens are resampled with replacement, which is the cluster the measures are
computed over, and every quantity is recomputed on each resample.

It answers two questions the first cannot. How wide are the differences in the
within-target and between-target terms that the inversion rule is read off?
And are the pairs where the rule's prediction and the observed screening
inversion disagree a matter of uncertainty or of the screening measure genuinely
not following the within-target term?

One fit per model is used (seed 0 where a model has one), because this bootstrap
is about the test set rather than the training draw.

    python3 public_dti_bootstrap.py --root /path/to/DrugBAN/datasets
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import public_dti_decomp as P                                   # noqa: E402
import public_dti_families as FAM                               # noqa: E402

TCOL, YCOL = "Protein", "Y"
MET = ["hits_at_budget", "precision_at_5", "ef_5"]
ORDER = ["TargetPrior", "MorganNaiveBayes", "MorganLogistic", "MorganLinearSVM",
         "MorganRandomForest", "MorganExtraTrees", "MorganHistGB", "MorganMLP",
         "DrugBAN"]


def fitted_scores(root, ds):
    """Every predictor's test scores on one split, one fit each."""
    train, test = P.load(root, ds, "random")
    out = {}
    p_prior, _ = P.prior_scores(train, test, TCOL, YCOL)
    build = P.featurise([train, test], TCOL)
    Xtr, ftr = build(train)
    Xte, fte = build(test)
    ytr = ftr[YCOL].values.astype(int)
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    models = [("MorganLogistic", lambda: LogisticRegression(
                   max_iter=1500, C=0.1, class_weight="balanced")),
              ("MorganRandomForest", lambda: RandomForestClassifier(
                   n_estimators=150, min_samples_leaf=3, n_jobs=-1,
                   random_state=0, class_weight="balanced")),
              ("MorganHistGB", lambda: HistGradientBoostingClassifier(
                   max_iter=150, random_state=0))]
    models += [(n, mk) for n, _, mk in FAM.families(0)]
    for name, mk in models:
        m = mk()
        m.fit(Xtr, ytr)
        out[name] = FAM.score(m, Xte)
        print("   fitted %s" % name, flush=True)
    # the prior is computed on the untrimmed test frame; align it to fte
    keep = test.index.isin(fte.index)
    out["TargetPrior"] = np.asarray(p_prior)[keep]
    # DrugBAN is not refitted here: its saved seed-42 test predictions are
    # aligned row for row to this test frame and resampled like any other
    # fixed score vector
    dp = "results/drugban/%s_random_seed42_test_predictions.csv" % ds
    d = pd.read_csv(dp)
    assert (d["Protein"].values == fte["Protein"].values).all()
    assert (d["Y"].values == fte[YCOL].values).all()
    out["DrugBAN"] = d["y_score"].to_numpy(float)
    return fte, fte[YCOL].values.astype(int), out


def measures(frame, y, p, tcol, rng):
    d = P.decompose(y, p, frame[tcol].values)
    sc, _ = P.screening(frame, y, p, tcol, seed=int(rng.integers(1 << 30)))
    return dict(auc_pooled=d["auc_pooled"], auc_within=d["auc_within"],
                auc_between=d["auc_between"], **sc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--out", default="results/public_dti_bootstrap.csv")
    a = ap.parse_args()
    rows = []
    cache = a.out.replace(".csv", "_scores.npz")
    for ds in ("bindingdb", "biosnap"):
        print("\n== %s ==" % ds, flush=True)
        cf = cache.replace(".npz", "_%s.npz" % ds)
        if os.path.exists(cf):
            z = np.load(cf, allow_pickle=True)
            fte = pd.read_pickle(cf.replace(".npz", ".pkl"))
            y = z["y"]
            scores = {m: z[m] for m in ORDER}
            print("   reusing cached fits", flush=True)
        else:
            fte, y, scores = fitted_scores(a.root, ds)
            np.savez_compressed(cf, y=y, **scores)
            fte.to_pickle(cf.replace(".npz", ".pkl"))
        tgt = fte[TCOL].values
        groups = {t: np.where(tgt == t)[0] for t in np.unique(tgt)}
        names = np.array(sorted(groups))
        rng = np.random.default_rng(0)
        for b in range(a.replicates):
            pick = rng.integers(0, len(names), len(names))
            idx = np.concatenate([groups[names[i]] for i in pick])
            # a resampled target appearing twice must be two screens, not one
            lab = np.concatenate([np.full(len(groups[names[i]]), k)
                                  for k, i in enumerate(pick)])
            sub = fte.iloc[idx].copy()
            sub["_t"] = lab
            yy = y[idx]
            for m in ORDER:
                v = measures(sub, yy, scores[m][idx], "_t", rng)
                rows.append(dict(dataset=ds, model=m, replicate=b, **v))
            if (b + 1) % 100 == 0:
                print("   %d/%d" % (b + 1, a.replicates), flush=True)
    D = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    D.to_csv(a.out, index=False)
    print("\nwrote %s" % a.out)


if __name__ == "__main__":
    main()
