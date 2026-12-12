#!/usr/bin/env python3
"""Does the inversion reach model families beyond the three reference learners?

Every pairwise rank inversion on the two public benchmarks involves random
forest, which leaves open whether what we observe is a property of the metric
or of how random forests score. This script answers that by adding model
families, at fixed settings and with no tuning, and asking two questions:

  1. do inverting pairs appear that contain no random forest?
  2. does the rule the decomposition implies keep predicting which pairs
     invert?

That rule is fixed before these models are run. Since w is below 0.002 on both
benchmarks, a pooled AUROC is almost exactly the between-target term, while a
per-target screen is ordered by the within-target one. A pair should therefore
invert exactly when the two terms order it oppositely:

    invert(a, b)  <=>  sign(between_a - between_b) != sign(within_a - within_b)

The families are chosen for difference of inductive bias, not for outcome:
Bernoulli naive Bayes (generative, independent bits), extra trees (randomised
tree ensemble), a linear support vector machine (margin), and a
single-hidden-layer perceptron (dense non-linear). Together with the target
prior, logistic regression, random forest, gradient boosting and DrugBAN this
gives nine predictors and 36 pairs per benchmark.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import public_dti_decomp as P                                   # noqa: E402

TCOL, YCOL = "Protein", "Y"


def families(seed):
    from sklearn.naive_bayes import BernoulliNB
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.svm import LinearSVC
    from sklearn.neural_network import MLPClassifier
    return [
        ("MorganNaiveBayes", False, lambda: BernoulliNB()),
        ("MorganLinearSVM", False,
         lambda: LinearSVC(C=0.1, class_weight="balanced", max_iter=3000)),
        ("MorganExtraTrees", True,
         lambda: ExtraTreesClassifier(n_estimators=150, min_samples_leaf=3,
                                      n_jobs=-1, random_state=seed,
                                      class_weight="balanced")),
        ("MorganMLP", True,
         lambda: MLPClassifier(hidden_layer_sizes=(128,), max_iter=60,
                               random_state=seed, early_stopping=True)),
    ]


def score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)        # a monotone score is enough


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/public_dti_families.csv")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    rows = []
    for ds in ("bindingdb", "biosnap"):
        train, test = P.load(a.root, ds, "random")
        build = P.featurise([train, test], TCOL)
        Xtr, ftr = build(train)
        Xte, fte = build(test)
        ytr = ftr[YCOL].values.astype(int)
        yte = fte[YCOL].values.astype(int)
        for seed in range(a.seeds):
            for name, stochastic, make in families(seed):
                if not stochastic and seed != 0:
                    continue
                m = make()
                m.fit(Xtr, ytr)
                p = score(m, Xte)
                d = P.decompose(yte, p, fte[TCOL].values)
                from sklearn.metrics import roc_auc_score
                assert abs(d["auc_pooled"] - roc_auc_score(yte, p)) < 1e-9
                sc, n = P.screening(fte, yte, p, TCOL)
                rows.append(dict(dataset=ds, split="random", model=name,
                                 seed=seed if stochastic else -1,
                                 n_screens=n, **d, **sc))
                print("  %-10s %-18s seed %2d  pooled %.4f  within %.4f  "
                      "hits %.3f  EF@5%% %.3f"
                      % (ds, name, seed, d["auc_pooled"], d["auc_within"],
                         sc["hits_at_budget"], sc["ef_5"]), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("\nwrote %s" % a.out)


if __name__ == "__main__":
    main()
