"""Decompose each fold's pooled AUC into within- and between-receptor parts.

The receptor prior gives every molecule tested against one receptor the same
score, so the only pairs it can order are pairs drawn from different receptors.
A pooled AUC therefore mixes two abilities that a benchmark ought to keep apart:
telling a promiscuous receptor from a selective one, and telling an agonist of a
given receptor from a non-agonist of that same receptor. This script measures
both, exactly, on the same folds the benchmark scores.

The identity used is the Mann-Whitney form of the AUC. Over a fold with P
positives and N negatives there are P*N ordered positive-negative pairs, and

    AUC = (number of pairs the scores order correctly + half the ties) / (P*N).

Writing W for the pairs whose two records share a receptor and B for the rest,
the same count splits, so

    AUC_pooled = (|W| AUC_within + |B| AUC_between) / (|W| + |B|),

an identity, not an approximation: the two components and their weights are
reported per fold and the identity is asserted back against the pooled value.
AUC_within is pooled over receptors by pair count; a macro average over the
receptors that carry both classes is reported beside it, because a pair-weighted
figure follows whichever receptor was screened hardest.

Usage:
    python within_receptor.py --bench bench_out --out outputs
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import run_benchmark as rb


def wins(scores, pos):
    """Correctly ordered positive-negative pairs, counting each tie as a half.

    Average ranks make the half-credit for ties fall out of the arithmetic, so
    this is the Mann-Whitney U of the positives against the negatives.
    """
    n_pos = int(pos.sum())
    n_neg = int(len(pos) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0
    r = rankdata(scores)
    u = r[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u), n_pos * n_neg


def decompose(y, p, rec):
    """Split a fold's AUC into its within- and between-receptor components."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=float)
    rec = np.asarray(rec)

    u_all, n_all = wins(p, y)
    u_w, n_w, per_receptor = 0.0, 0, []
    for r in np.unique(rec):
        m = rec == r
        u_r, n_r = wins(p[m], y[m])
        if n_r:
            u_w += u_r
            n_w += n_r
            per_receptor.append(u_r / n_r)
    u_b, n_b = u_all - u_w, n_all - n_w

    out = dict(
        auc_pooled=u_all / n_all if n_all else np.nan,
        auc_within=u_w / n_w if n_w else np.nan,
        auc_between=u_b / n_b if n_b else np.nan,
        auc_within_macro=float(np.mean(per_receptor)) if per_receptor else np.nan,
        n_receptors_both_classes=len(per_receptor),
        pairs_within=n_w, pairs_between=n_b,
        frac_pairs_within=n_w / n_all if n_all else np.nan,
    )
    # The decomposition is an identity; a drift here would mean a counting bug.
    if n_all and n_w and n_b:
        recon = (n_w * out["auc_within"] + n_b * out["auc_between"]) / n_all
        assert abs(recon - out["auc_pooled"]) < 1e-9, (recon, out["auc_pooled"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True,
                    help="directory holding records.csv and folds_T*.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", required=True,
                    help="the released results.csv, to check every refitted "
                         "pooled AUC against the run the paper reports")
    ap.add_argument("--prior-only", action="store_true",
                    help="decompose the receptor prior alone. Its scores are the "
                         "training-fold positive rate per receptor, so they need "
                         "no fitting and no design matrix, which makes this "
                         "runnable on a benchmark too large to refit here.")
    ap.add_argument("--save-preds",
                    help="directory to write per-fold predictions to, as "
                         "<task>_<fold>_<model>.npz holding y, p and rec. The "
                         "composition stress test resamples these, so it needs "
                         "no refitting.")
    ap.add_argument("--tasks", default="T1,T2,T3")
    ap.add_argument("--x",
                    help="path to a cached design matrix (X.npy) from the "
                         "benchmark run. On a large panel, recomputing the "
                         "fingerprints here as well as holding the models "
                         "exhausts memory; loading the matrix the run already "
                         "wrote avoids that and guarantees it is the same one.")
    ap.add_argument("--train-cap", type=int, default=0,
                    help="mirror a benchmark whose own run capped the training "
                         "set: subsample it to this many records with seed 0, "
                         "as the GPCR arm's frozen specification requires. "
                         "Without it the refit trains on more data than the "
                         "released run did and the pooled-AUC assertion fires.")
    ap.add_argument("--models",
                    help="comma-separated subset of the reference models")
    ap.add_argument("--t2-folds",
                    help="csv of the T2 folds actually scored, when the run "
                         "sampled them")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    released = pd.read_csv(a.results).set_index(["task", "fold", "model"]).auc
    R = pd.read_csv(os.path.join(a.bench, "records.csv"))
    if a.prior_only:
        X = None
    elif a.x:
        X = np.load(a.x, mmap_mode="r")
        assert X.shape[0] == len(R), (X.shape, len(R))
        print("design matrix %s loaded from %s" % (X.shape, a.x))
    else:
        X = rb.featurise(R)
    t2keep = (set(pd.read_csv(a.t2_folds).fold.astype(str))
              if a.t2_folds else None)
    y = R.y.values
    pos_of = {r: i for i, r in enumerate(R.record_id)}

    a_prior_only = a.prior_only
    rows = []
    done_keys = set()
    ckpt = os.path.join(a.out, "within_receptor.csv")
    if os.path.exists(ckpt):
        prev = pd.read_csv(ckpt)
        rows = prev.to_dict("records")
        done_keys = set(zip(prev.task, prev.fold.astype(str)))
        print("resuming: %d fold-model rows already done" % len(rows))
    for task in a.tasks.split(","):
        folds = pd.read_csv(os.path.join(a.bench, "folds_%s.csv" % task))
        for fold, g in folds.groupby("fold"):
            if task == "T2" and t2keep is not None and str(fold) not in t2keep:
                continue
            if (task, str(fold)) in done_keys:
                continue
            te = np.array([pos_of[r] for r in g.record_id])
            tr = rb.train_index(R, folds, task, fold, te)
            if a.train_cap and len(tr) > a.train_cap:
                tr = np.sort(np.random.RandomState(0).choice(
                    tr, a.train_cap, replace=False))
            if (len(te) < rb.MIN_TEST or len(np.unique(y[te])) < 2
                    or y[te].sum() < rb.MIN_POS):
                continue
            # The harness rebuilds a pair-level consensus label from the
            # training sources on T1 and uses the observed call on T2 and T3
            # (run_benchmark.main passes use_consensus = (task == 'T1')).
            # Refitting on the observed call throughout silently trained T1 on
            # different labels and moved its pooled AUC by about 0.017, so the
            # rule is mirrored here and every pooled AUC is checked against the
            # released run below.
            if task == "T1":
                cons = pd.Series(y[tr], index=R.key.values[tr]).groupby(level=0).mean()
                ytr = (pd.Series(R.key.values[tr]).map(cons).values > 0.5).astype(int)
            else:
                ytr = y[tr]
            models = rb.reference_models()
            if a_prior_only:
                models = {k: v for k, v in models.items() if v == "prior"}
            if a.models:
                want = set(a.models.split(","))
                models = {k: v for k, v in models.items() if k in want}
            for name, mk in models.items():
                if mk == "prior":
                    rate = pd.Series(ytr, index=R.rec.values[tr]).groupby(level=0).mean()
                    p = np.array([rate.get(r, ytr.mean()) for r in R.rec.values[te]])
                else:
                    mdl = mk()
                    # one model's arrays at a time: a 150k x 1084 training
                    # block in float64 is 1.3 GB and four live models on this
                    # panel exceed the memory available
                    Xtr = np.ascontiguousarray(X[tr])
                    mdl.fit(Xtr, ytr)
                    del Xtr
                    p = mdl.predict_proba(np.ascontiguousarray(X[te]))[:, 1]
                    del mdl
                if a.save_preds:
                    os.makedirs(a.save_preds, exist_ok=True)
                    np.savez_compressed(
                        os.path.join(a.save_preds, "%s__%s__%s.npz"
                                     % (task, str(fold).replace("/", "_"), name)),
                        y=y[te], p=p, rec=R.rec.values[te])
                d = decompose(y[te], p, R.rec.values[te])
                assert abs(d["auc_pooled"] - roc_auc_score(y[te], p)) < 1e-9
                # The decisive check: the refitted model must reproduce the
                # per-fold AUC of the released run. Asserting the decomposition
                # only against its own predictions cannot detect a difference in
                # how the models were trained, which is the error this guards.
                ref = released.get((task, fold, name))
                if ref is not None and not np.isnan(ref):
                    assert abs(d["auc_pooled"] - ref) < 5e-4, (
                        task, fold, name, d["auc_pooled"], ref)
                rows.append(dict(task=task, fold=fold, model=name,
                                 n_test=len(te), **d))
            # checkpoint after every fold: a long ChEMBL run can be
            # interrupted, and resuming beats restarting
            pd.DataFrame(rows).to_csv(
                os.path.join(a.out, "within_receptor.csv"), index=False)
            print("  %-3s %-28s done" % (task, str(fold)[:28]), flush=True)

    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "within_receptor.csv"), index=False)

    summary = {}
    for task in a.tasks.split(","):
        s = D[D.task == task]
        summary[task] = {
            m: {k: round(float(s[s.model == m][k].mean()), 4)
                for k in ("auc_pooled", "auc_within", "auc_between",
                          "auc_within_macro", "frac_pairs_within")}
            for m in s.model.unique()}
        summary[task]["n_folds"] = int(s.fold.nunique())
    with open(os.path.join(a.out, "within_receptor_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
