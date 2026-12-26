#!/usr/bin/env python3
"""Refit the stochastic reference models on the public splits at several seeds.

DrugBAN is reported over five seeds in this paper, and the two tree ensembles
have a seed of their own; reporting them from a single fit alongside a
five-seed mean is not a like-for-like comparison, and on enrichment at 5 per
cent the single draw can sit more than a standard deviation from the mean. This
script refits every stochastic reference model at seeds 0-4 on each public
split and writes every measure per seed, so the table and the figure can carry
means and spreads on the same footing as DrugBAN.

The target-only prior and L2 logistic regression are deterministic at these
settings; they are evaluated once and written with seed -1.

    python3 public_dti_seed_sweep.py --root /path/to/DrugBAN/datasets \
        --out results/public_dti_seed_sweep.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import public_dti_decomp as P                                   # noqa: E402

TCOL, YCOL = "Protein", "Y"
SEEDS = range(5)


def learners(seed):
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    return [
        ("MorganLogistic", False,
         lambda: LogisticRegression(max_iter=1500, C=0.1,
                                    class_weight="balanced")),
        ("MorganRandomForest", True,
         lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                        n_jobs=-1, random_state=seed,
                                        class_weight="balanced")),
        ("MorganHistGB", True,
         lambda: HistGradientBoostingClassifier(max_iter=150,
                                                random_state=seed)),
    ]


def record(rows, ds, split, model, seed, y, p, frame):
    d = P.decompose(y, p, frame[TCOL].values)
    from sklearn.metrics import roc_auc_score
    assert abs(d["auc_pooled"] - roc_auc_score(y, p)) < 1e-9
    sc, n = P.screening(frame, y, p, TCOL)
    rows.append(dict(dataset=ds, split=split, model=model, seed=seed,
                     n_screens=n, **d, **sc))
    print("  %-10s %-19s seed %2d  pooled %.4f  within %.4f  hits %.3f  "
          "EF@5%% %.3f" % (ds, model, seed, d["auc_pooled"], d["auc_within"],
                           sc["hits_at_budget"], sc["ef_5"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/public_dti_seed_sweep.csv")
    ap.add_argument("--datasets", default="bindingdb,biosnap,human")
    a = ap.parse_args()
    rows = []
    for ds in a.datasets.split(","):
        got = P.load(a.root, ds, "random")
        if got is None:
            continue
        train, test = got
        y = test[YCOL].values.astype(int)
        p_prior, _ = P.prior_scores(train, test, TCOL, YCOL)
        record(rows, ds, "random", "TargetPrior", -1, y, p_prior, test)
        build = P.featurise([train, test], TCOL)
        Xtr, ftr = build(train)
        Xte, fte = build(test)
        ytr = ftr[YCOL].values.astype(int)
        yte = fte[YCOL].values.astype(int)
        for seed in SEEDS:
            for name, stochastic, make in learners(seed):
                if not stochastic and seed != 0:
                    continue
                m = make()
                m.fit(Xtr, ytr)
                record(rows, ds, "random", name, seed if stochastic else -1,
                       yte, m.predict_proba(Xte)[:, 1], fte)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("\nwrote %s" % a.out)


if __name__ == "__main__":
    main()
