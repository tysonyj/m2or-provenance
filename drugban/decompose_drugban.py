#!/usr/bin/env python3
"""Decompose DrugBAN's released test predictions, with no retraining.

Reads the per-pair test predictions written by drugban_gpu.py
(results/drugban/<dataset>_<split>_seed<N>_test_predictions.csv) and applies
exactly the functions that public_dti_decomp.py applies to the model-free
comparators, so the DrugBAN rows of Table S5 are produced by the same code
that produced the other rows.

    python3 drugban/decompose_drugban.py            # writes drugban_decomposition.csv

Reproduces results/drugban/drugban_decomposition.csv from the released
predictions alone; no GPU, no DrugBAN checkpoint, no DGL.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from public_dti_decomp import pair_weight, screening            # noqa: E402
from within_receptor import decompose                           # noqa: E402

RES = os.path.join(ROOT, "results", "drugban")
TCOL = "Protein"


def one(path):
    d = pd.read_csv(path)
    y = d["Y"].to_numpy(int)
    p = d["y_score"].to_numpy(float)
    tgt = d[TCOL].to_numpy()

    dec = decompose(y, p, tgt)
    w, _, _ = pair_weight(y, tgt)
    sc, n_screens = screening(d, y, p, TCOL, seed=0)

    both = sum(1 for _, g in d.groupby(TCOL) if 0 < g["Y"].mean() < 1)
    return {
        "dataset": d["dataset"].iat[0],
        "split": d["split"].iat[0],
        "seed": int(d["seed"].iat[0]),
        "model": "DrugBAN",
        "n_test": len(d),
        "n_targets": d[TCOL].nunique(),
        "prevalence": y.mean(),
        "w": w,
        "n_screens": n_screens,
        "auc_pooled": dec["auc_pooled"],
        "auc_within": dec["auc_within"],
        "auc_between": dec["auc_between"],
        "auc_within_macro": dec["auc_within_macro"],
        "n_receptors_both_classes": both,
        "pairs_within": dec["pairs_within"],
        "pairs_between": dec["pairs_between"],
        "frac_pairs_within": dec["frac_pairs_within"],
        "precision_at_5": sc["precision_at_5"],
        "ef_5": sc["ef_5"],
        "hits_at_budget": sc["hits_at_budget"],
    }


def main():
    files = sorted(glob.glob(os.path.join(RES, "*_test_predictions.csv")))
    if not files:
        sys.exit("no prediction files in %s" % RES)
    rows = [one(f) for f in files]
    out = pd.DataFrame(rows).sort_values(["dataset", "split", "seed"])
    dest = os.path.join(RES, "drugban_decomposition.csv")
    out.to_csv(dest, index=False)

    # The identity is exact, so check it rather than assert it in prose.
    bad = (out.auc_pooled
           - (out.w * out.auc_within + (1 - out.w) * out.auc_between)).abs().max()
    print(out[["dataset", "seed", "w", "auc_pooled", "auc_within",
               "auc_between", "ef_5", "hits_at_budget"]].to_string(index=False))
    print("\nmax |pooled - (w*within + (1-w)*between)| = %.3e" % bad)
    print("wrote %s" % dest)
    if bad > 1e-9:
        sys.exit("identity does not close")


if __name__ == "__main__":
    main()
