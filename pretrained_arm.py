"""Run the same benchmark with a pretrained molecular embedding in place of
Morgan fingerprints.

Reviewers of this work asked, reasonably, whether the pattern we report is a
property of the evaluation or of the two traditional feature sets we ran. This
arm substitutes a pretrained chemical language model's sentence embedding for
the 1024 Morgan bits, keeps the receptor one-hot, keeps the folds, the labels,
the consensus rule and the statistics, and reports the same three quantities:
the pooled AUROC, its within- and between-receptor terms, and what the model is
worth in a per-receptor screen.

It is not pre-specified. It was added after the pre-registered analyses were
complete and is reported as a post-hoc robustness arm, whichever way it comes
out.

Usage:
    python pretrained_arm.py --bench bench_out --out outputs \
        [--model seyonec/ChemBERTa-zinc-base-v1]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import run_benchmark as rb
from within_receptor import decompose


def embed(smiles, model_name, batch=64):
    """Mean-pooled last hidden state, one vector per unique SMILES."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(smiles), batch):
            chunk = [str(s) for s in smiles[i:i + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=256,
                      return_tensors="pt")
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
            print("    embedded %d/%d" % (min(i + batch, len(smiles)),
                                          len(smiles)), flush=True)
    return np.vstack(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="seyonec/ChemBERTa-zinc-base-v1")
    ap.add_argument("--tasks", default="T1,T2,T3")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    R = pd.read_csv(os.path.join(a.bench, "records.csv"))
    y = R.y.values

    cache = os.path.join(a.out, "embeddings.npz")
    uniq = R.drop_duplicates("ikey")[["ikey", "smi"]].reset_index(drop=True)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        E, keys = z["E"], list(z["keys"])
    else:
        print("embedding %d unique molecules with %s" % (len(uniq), a.model))
        E = embed(uniq.smi.tolist(), a.model)
        keys = uniq.ikey.tolist()
        np.savez_compressed(cache, E=E, keys=np.array(keys, dtype=object))
    row_of = {k: i for i, k in enumerate(keys)}
    M = E[[row_of[k] for k in R.ikey]]

    # receptor one-hot, exactly as the harness builds it
    recs = sorted(R.rec.unique())
    col_of = {r: i for i, r in enumerate(recs)}
    H = np.zeros((len(R), len(recs)), dtype=np.float32)
    H[np.arange(len(R)), [col_of[r] for r in R.rec]] = 1.0
    X = np.hstack([M, H])
    print("design matrix", X.shape)

    models = {
        "PretrainedLogistic": lambda: LogisticRegression(
            max_iter=2000, C=0.1, class_weight="balanced"),
        "PretrainedHistGB": lambda: HistGradientBoostingClassifier(
            max_iter=150, random_state=0),
    }

    pos_of = {r: i for i, r in enumerate(R.record_id)}
    rows, preds_dir = [], os.path.join(a.out, "preds")
    os.makedirs(preds_dir, exist_ok=True)
    for task in a.tasks.split(","):
        folds = pd.read_csv(os.path.join(a.bench, "folds_%s.csv" % task))
        for fold, g in folds.groupby("fold"):
            te = np.array([pos_of[r] for r in g.record_id])
            tr = rb.train_index(R, folds, task, fold, te)
            if (len(te) < rb.MIN_TEST or len(np.unique(y[te])) < 2
                    or y[te].sum() < rb.MIN_POS):
                continue
            if task == "T1":
                cons = pd.Series(y[tr], index=R.key.values[tr]).groupby(level=0).mean()
                ytr = (pd.Series(R.key.values[tr]).map(cons).values > 0.5).astype(int)
            else:
                ytr = y[tr]
            for name, mk in models.items():
                m = mk()
                m.fit(X[tr], ytr)
                p = m.predict_proba(X[te])[:, 1]
                np.savez_compressed(
                    os.path.join(preds_dir, "%s__%s__%s.npz"
                                 % (task, str(fold).replace("/", "_"), name)),
                    y=y[te], p=p, rec=R.rec.values[te])
                d = decompose(y[te], p, R.rec.values[te])
                assert abs(d["auc_pooled"] - roc_auc_score(y[te], p)) < 1e-9
                rows.append(dict(task=task, fold=fold, model=name,
                                 n_test=len(te), **d))
            print("  %-3s %-26s done" % (task, str(fold)[:26]), flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "pretrained_decomp.csv"), index=False)

    s = {}
    for task in a.tasks.split(","):
        t = D[D.task == task]
        s[task] = {m: {k: round(float(t[t.model == m][k].mean()), 4)
                       for k in ("auc_pooled", "auc_within", "auc_between",
                                 "auc_within_macro", "frac_pairs_within")}
                   for m in t.model.unique()}
        s[task]["n_folds"] = int(t.fold.nunique())
    with open(os.path.join(a.out, "pretrained_summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
