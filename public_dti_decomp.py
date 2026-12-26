#!/usr/bin/env python3
"""Apply the decomposition to published drug-target interaction benchmarks.

The argument of this paper is about an evaluation, not about one data set, so
it should be checkable on the benchmarks other groups actually report on. Three
of those ship canonical train/validation/test splits: BindingDB, BioSNAP and
Human, as distributed with DrugBAN (Bai et al., Nat. Mach. Intell. 2023) and
used by a long line of DTI papers reporting pooled AUROCs above 0.9.

Two of the quantities this paper asks for need no model at all:

  w                     the share of test positive-negative pairs that share a
                        target, computable from the test labels alone, before
                        anything is trained;
  the target-only prior each target's positive rate in the training split,
                        carrying no chemical information, whose within-target
                        AUROC is 0.500 by construction.

So a reader can audit any published benchmark for the effect described here
without retraining anything, and without access to any model's predictions. For
context we also fit the paper's own gradient booster on Morgan fingerprints, so
that the table carries one chemistry-aware model whose terms can be compared
with the prior's; it is not a reimplementation of any published model and is not
presented as one.

    python public_dti_decomp.py --root /path/to/DrugBAN/datasets --out outputs

Writes public_dti_decomposition.csv (one row per dataset, split and model).
"""
import argparse
import os

import numpy as np
import pandas as pd

from within_receptor import decompose

DATASETS = ["bindingdb", "biosnap", "human"]
SPLITS = ["random", "cold", "cluster"]
FP_BITS = 1024
BUDGET = 10
MIN_SCREEN = 10
TIE_DRAWS = 20


def load(root, ds, split):
    """Return (train, test) for a split, or None if that split is absent.

    The cluster split is distributed as source_train / target_train /
    target_test: the model trains on the source cluster and is evaluated on a
    held-out cluster of targets, which is the out-of-distribution setting those
    papers report separately.
    """
    base = os.path.join(root, ds, split)
    if not os.path.isdir(base):
        return None
    if split == "cluster":
        tr = os.path.join(base, "source_train.csv")
        te = os.path.join(base, "target_test.csv")
    else:
        tr, te = os.path.join(base, "train.csv"), os.path.join(base, "test.csv")
    if not (os.path.exists(tr) and os.path.exists(te)):
        return None
    return pd.read_csv(tr), pd.read_csv(te)


def pair_weight(y, tgt):
    """w from labels and target identity alone -- no model, no predictions."""
    y = np.asarray(y).astype(bool)
    tgt = np.asarray(tgt)
    P, N = int(y.sum()), int((~y).sum())
    if P == 0 or N == 0:
        return np.nan, 0, 0
    within = 0
    for t in np.unique(tgt):
        m = tgt == t
        within += int(y[m].sum()) * int((~y[m]).sum())
    return within / (P * N), within, P * N - within


def prior_scores(train, test, tcol, ycol):
    """Each target's positive rate in the training split; global rate if unseen."""
    rate = train.groupby(tcol)[ycol].mean()
    base = float(train[ycol].mean())
    s = test[tcol].map(rate)
    seen = s.notna()
    return s.fillna(base).values.astype(float), float(seen.mean())


def featurise(frames, tcol):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    rdBase.DisableLog("rdApp.error")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    smis = pd.unique(pd.concat([f.SMILES for f in frames]))
    cache = {}
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        cache[s] = (np.array(gen.GetFingerprint(mol), dtype=np.uint8)
                    if mol is not None else None)
    # Targets are protein sequences; the identifier is the sequence itself, and
    # the one-hot is built over the training targets only, so a target unseen in
    # training gets an all-zero block rather than a column of its own.
    tgts = sorted(frames[0][tcol].unique())
    idx = {t: i for i, t in enumerate(tgts)}

    def build(f):
        keep = f.SMILES.map(lambda s: cache.get(s) is not None).values
        f = f[keep]
        F = np.stack(f.SMILES.map(cache).values).astype(np.float32)
        T = np.zeros((len(f), len(tgts)), dtype=np.float32)
        for row, t in enumerate(f[tcol].values):
            if t in idx:
                T[row, idx[t]] = 1.0
        return np.hstack([F, T]), f

    return build


def screen_one(y, p, rng):
    """precision@5, EF@5%, and actives found when BUDGET assays are spent."""
    n, n_pos = len(y), int(y.sum())
    prev = n_pos / n
    out = {"precision_at_5": [], "ef_5": [], "hits_at_budget": []}
    for _ in range(TIE_DRAWS):
        order = np.lexsort((rng.random(n), -p))
        k5 = max(1, int(round(0.05 * n)))
        out["precision_at_5"].append(y[order[:min(5, n)]].mean())
        out["ef_5"].append((y[order[:k5]].mean() / prev) if prev > 0 else np.nan)
        out["hits_at_budget"].append(y[order[:min(BUDGET, n)]].sum())
    return {k: float(np.mean(v)) for k, v in out.items()}


def screening(test, y, p, tcol, seed=0):
    """Per-target screening measures, averaged over the targets of the split."""
    rng = np.random.default_rng(seed)
    tgt = test[tcol].values
    rows = []
    for t in np.unique(tgt):
        m = tgt == t
        yy, pp = y[m].astype(int), p[m]
        if len(yy) < MIN_SCREEN or yy.sum() < 1 or yy.sum() == len(yy):
            continue
        rows.append(screen_one(yy, pp, rng))
    if not rows:
        return {k: np.nan for k in ("precision_at_5", "ef_5", "hits_at_budget")}, 0
    D = pd.DataFrame(rows)
    return {c: float(D[c].mean()) for c in D.columns}, len(D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="DrugBAN datasets directory")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-learner", action="store_true",
                    help="skip the fingerprint model; w and the prior need none")
    a = ap.parse_args()
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression

    tcol, ycol = "Protein", "Y"
    rows = []
    for ds in DATASETS:
        for split in SPLITS:
            got = load(a.root, ds, split)
            if got is None:
                continue
            train, test = got
            y = test[ycol].values.astype(int)
            w, n_w, n_b = pair_weight(y, test[tcol].values)
            seen_t = test[tcol].isin(set(train[tcol])).mean()
            print("\n== %s / %s ==" % (ds, split))
            print("  train %6d  test %6d  targets(test) %5d  prevalence %.3f"
                  % (len(train), len(test), test[tcol].nunique(), y.mean()))
            print("  test records per target %.2f   targets seen in training %.1f%%"
                  % (len(test) / test[tcol].nunique(), 100 * seen_t))
            print("  w = %.4f   (within-target pairs %d of %d)"
                  % (w, n_w, n_w + n_b))

            arms = {}
            p_prior, cov = prior_scores(train, test, tcol, ycol)
            arms["TargetPrior"] = (p_prior, test, y)
            if not a.no_learner:
                build = featurise([train, test], tcol)
                Xtr, ftr = build(train)
                Xte, fte = build(test)
                ytr = ftr[ycol].values.astype(int)
                # The same three learners the paper uses throughout, at the
                # same fixed settings (run_benchmark.py reference_models), so
                # that this is the paper's own model set applied to someone
                # else's benchmark rather than a set chosen here.
                yte = fte[ycol].values.astype(int)
                for nm, mk in [
                        ("MorganHistGB",
                         lambda: HistGradientBoostingClassifier(
                             max_iter=150, random_state=0)),
                        ("MorganLogistic",
                         lambda: LogisticRegression(
                             max_iter=1500, C=0.1, class_weight="balanced")),
                        ("MorganRandomForest",
                         lambda: RandomForestClassifier(
                             n_estimators=150, min_samples_leaf=3, n_jobs=-1,
                             random_state=0, class_weight="balanced"))]:
                    mm = mk()
                    mm.fit(Xtr, ytr)
                    arms[nm] = (mm.predict_proba(Xte)[:, 1], fte, yte)

            for name, (p, frame, yy) in arms.items():
                d = decompose(yy, p, frame[tcol].values)
                # The decomposition asserts the identity internally; this
                # asserts its pooled value against an independent implementation
                # so that a counting error cannot pass as a plausible number.
                from sklearn.metrics import roc_auc_score
                ref = roc_auc_score(yy, p)
                assert abs(d["auc_pooled"] - ref) < 1e-9, (ds, split, name,
                                                           d["auc_pooled"], ref)
                sc, n_screens = screening(frame, yy, p, tcol)
                rows.append(dict(dataset=ds, split=split, model=name,
                                 n_test=len(frame), n_targets=frame[tcol].nunique(),
                                 prevalence=float(yy.mean()), w=w,
                                 targets_seen_in_training=float(seen_t),
                                 prior_coverage=cov if name == "TargetPrior" else np.nan,
                                 n_screens=n_screens, **d, **sc))
                print("  %-13s pooled %.3f  within %.3f  between %.3f   "
                      "prec@5 %.3f  EF@5%% %.2f  hits@%d %.2f  (%d screens)"
                      % (name, d["auc_pooled"], d["auc_within"], d["auc_between"],
                         sc["precision_at_5"], sc["ef_5"], BUDGET,
                         sc["hits_at_budget"], n_screens))

    D = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "public_dti_decomposition.csv")
    D.to_csv(path, index=False)
    print("\nwrote %s" % path)


if __name__ == "__main__":
    main()
