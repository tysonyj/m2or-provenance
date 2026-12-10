#!/usr/bin/env python3
"""Does conditioning on the test concentration help a model transfer to a new
laboratory?

The main benchmark's unit is one observation per (pair, source): the source's
modal call, with the concentration it was measured at discarded. Calls depend
on that concentration (dose_stats.py), so the obvious remedy is to keep it: put
one row per raw measurement into the design matrix, with log10 of the screening
concentration and the assay context it was read out in, and let the learner
condition on both.

This script runs that remedy against its own control. Both arms use the same
rows, the same folds and the same learner; the treatment arm sees three extra
blocks of columns (log concentration, its square, and a one-hot assay context),
the control arm does not. Held-out-source folds are built on the subset of
records that carry a usable concentration, under the same eligibility rule as
T2, so the two arms differ in nothing but the features.

Two quantities are reported per fold: AUROC, and the expected calibration error
over ten equal-width bins of predicted probability. A remedy can help the second
without helping the first, which is the case worth separating -- a model that is
better calibrated on a new laboratory's assays is more useful even when its
ranking has not improved.

    python concentration_control.py --out bench_out [--model HistGB]

Writes concentration_control.csv: one row per fold and arm.
"""
import argparse
import os

import numpy as np
import pandas as pd

import run_benchmark as rb

SRC = "M2OR_20230428.csv"
SMI = "ikey_smiles.csv"
N_BINS = 10


def measurement_table(m2or_path, smiles_path):
    """One row per raw measurement carrying a positive screening concentration.

    The filters are the record-level filters of build_records (human, wild
    type, single compound, structure resolved) plus a usable concentration, so
    the rows here are the measurements that the (pair, source) records of the
    main benchmark were aggregated from.
    """
    from dose_stats import analysis_set

    # analysis_set applies exactly the record-level filters of build_records and
    # selects the screening-concentration fields (Value_Screen, Unit_Screen),
    # not the dose-response parameter. Reusing it keeps this control on the same
    # rows as the concentration statistics reported in the paper.
    d, _ = analysis_set(m2or_path)
    smi = pd.read_csv(smiles_path).drop_duplicates("InChIKey")
    d = d.merge(smi[["InChIKey", "SMILES"]], left_on="InChI Key",
                right_on="InChIKey", how="inner")

    # A value of zero or below is a vehicle or blank row, not a test
    # concentration, and is excluded exactly as in dose_stats.py; mM and uM are
    # the same quantity in different units.
    d = d[d.unit.notna() & d.val.notna() & (d.val > 0)].copy()
    d["uM"] = np.where(d.unit == "mM", d.val * 1000.0, d.val)
    d["ctx"] = (d.Cell_line.astype(str) + "|" + d.Assay.astype(str)
                + "|" + d.Gprotein.astype(str))
    d["y"] = d.y.astype(int)
    M = (d[["key", "rec", "InChI Key", "SMILES", "DOI", "uM", "ctx", "y"]]
         .rename(columns={"InChI Key": "ikey", "SMILES": "smi"})
         .sort_values(["key", "DOI", "uM"]).reset_index(drop=True))
    M.insert(0, "record_id", ["m%06d" % i for i in range(len(M))])
    return M


def features(M, arm, base=None):
    """Morgan bits and a receptor one-hot, optionally plus the concentration.

    The molecular and receptor blocks are built by the benchmark's own
    featurise, so the control arm's design matrix is the benchmark's design
    matrix evaluated on these rows. Two forms of the remedy are run, because the
    marginal positive rate by concentration band is not monotone: a linear term
    in log concentration, and a quadratic that can represent a turning point. If
    the remedy fails in both, the failure is not a choice of functional form.
    """
    X = rb.featurise(M) if base is None else base
    if arm == "control":
        return X
    lc = np.log10(M.uM.values).astype(np.float32)[:, None]
    ctx = pd.get_dummies(M.ctx, dtype=np.float32).values
    cols = [X, lc, ctx] if arm == "linear" else [X, lc, lc ** 2, ctx]
    return np.hstack(cols).astype(np.float32)


def eligible(M):
    cnt = M.DOI.value_counts()
    return [s for s in cnt.index
            if cnt[s] >= rb.MIN_SOURCE_RECORDS
            and M[M.DOI == s].y.nunique() == 2
            and M[M.DOI == s].y.sum() >= rb.MIN_POS]


def ece(y, p, n_bins=N_BINS):
    """Expected calibration error over equal-width bins of predicted probability.

    Bins with no predictions contribute nothing; the weights are the share of
    predictions in each bin, so the result is a probability-weighted mean
    absolute gap between confidence and accuracy.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--model", default="HistGB")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--smiles", default=SMI)
    a = ap.parse_args()
    from sklearn.metrics import roc_auc_score

    M = measurement_table(a.src, a.smiles)
    folds = eligible(M)
    print("measurements with a usable concentration %6d" % len(M))
    print("  receptor-molecule pairs                %6d" % M.key.nunique())
    print("  sources                                %6d" % M.DOI.nunique())
    print("  distinct assay contexts                %6d" % M.ctx.nunique())
    print("  eligible held-out sources              %6d" % len(folds))

    base = rb.featurise(M)
    ARMS = ["control", "linear", "quadratic"]
    D_X = {arm: features(M, arm, base) for arm in ARMS}
    for arm in ARMS:
        print("  design matrix, %-10s arm            %s" % (arm, D_X[arm].shape))

    mk = rb.reference_models()[a.model]
    rows = []
    for s in folds:
        te = np.where(M.DOI.values == s)[0]
        tr = np.where(M.DOI.values != s)[0]
        y_tr, y_te = M.y.values[tr], M.y.values[te]
        if len(np.unique(y_te)) < 2 or len(te) < rb.MIN_TEST:
            continue
        rec = dict(fold=s.split("/")[-1], n_train=len(tr), n_test=len(te),
                   prevalence=float(y_te.mean()))
        for arm, X in D_X.items():
            m = mk()
            m.fit(X[tr], y_tr)
            p = m.predict_proba(X[te])[:, 1]
            rec["auc_" + arm] = float(roc_auc_score(y_te, p))
            rec["ece_" + arm] = ece(y_te.astype(float), p)
        rows.append(rec)
        print("  %-26s AUC %.3f -> %.3f / %.3f   ECE %.3f -> %.3f / %.3f"
              % (rec["fold"][:26], rec["auc_control"], rec["auc_linear"],
                 rec["auc_quadratic"], rec["ece_control"], rec["ece_linear"],
                 rec["ece_quadratic"]))

    D = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "concentration_control.csv")
    D.to_csv(path, index=False)

    from scipy.stats import wilcoxon
    print("\n== %d held-out sources, learner %s ==" % (len(D), a.model))
    for metric, better in (("auc", "higher"), ("ece", "lower")):
        c = D[metric + "_control"].values
        for arm in ("linear", "quadratic"):
            t = D[metric + "_" + arm].values
            d = t - c
            n_better = int((d > 0).sum() if better == "higher" else (d < 0).sum())
            p = wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else float("nan")
            print("  %-4s %-9s  control %.3f  with concentration %.3f  "
                  "mean change %+.3f  better in %2d of %d  Wilcoxon p = %.3f"
                  % (metric.upper(), arm, c.mean(), t.mean(), d.mean(),
                     n_better, len(d), p))
    print("\nwrote %s" % path)


if __name__ == "__main__":
    main()
