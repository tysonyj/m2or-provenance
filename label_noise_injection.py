"""Is label noise sufficient to produce the top-rank inversion?

The restriction in M2OR_label_reliability_restriction.csv cannot separate label
quality from data density, because the receptors whose labels can be certified
are also the best measured. This asks the question from the other side: take a
panel whose labels are good (ChEMBL kinase T1, where the pooled and screening
orderings agree) and corrupt its TEST labels at the asymmetry measured on M2OR
(false negative 0.339, false positive 0.090; 22.8 per cent overall discordance).

Nothing is refitted. The released per-fold predictions are used as they stand,
so each target's ranking and its top-k set are fixed and only the labels move.
That is deliberate: a rank inversion is a property of the evaluation, not of
the fit, so perturbing the test labels asks the question the paper is about.

Writes results/chembl_label_noise_sweep.csv.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

FN, FP = 0.339, 0.090          # measured on M2OR; see the supplement
MODELS = ["ReceptorPrior", "Logistic", "RandomForest", "HistGB"]


def load(preds):
    folds = sorted({os.path.basename(f)[:-4].split("__")[1]
                    for f in glob.glob(os.path.join(preds, "*.npz"))})
    out = {}
    for fold in folds:
        d = {m: np.load(os.path.join(preds, "T1__%s__%s.npz" % (fold, m)),
                        allow_pickle=True)["p"].astype(float) for m in MODELS}
        z = np.load(os.path.join(preds, "T1__%s__HistGB.npz" % fold),
                    allow_pickle=True)
        y = z["y"].astype(int)
        rec = np.asarray([str(r) for r in z["rec"]])
        tgt = {t: np.where(rec == t)[0] for t in np.unique(rec)}
        rng0 = np.random.default_rng(0)
        topk = {}
        for m in MODELS:
            topk[m] = {}
            for t, ix in tgt.items():
                order = np.lexsort((rng0.random(len(ix)), -d[m][ix]))
                topk[m][t] = {5: ix[order[:5]], 10: ix[order[:10]],
                              "f5": ix[order[:max(1, int(round(0.05 * len(ix))))]]}
        out[fold] = dict(y=y, tgt=tgt, topk=topk,
                         ranks={m: rankdata(d[m]) for m in MODELS},
                         ranks_t={m: {t: rankdata(d[m][ix])
                                      for t, ix in tgt.items()} for m in MODELS})
    return folds, out


def auc(r, pos):
    a, b = pos.sum(), (~pos).sum()
    if a == 0 or b == 0:
        return np.nan, 0
    return (r[pos].sum() - a * (a + 1) / 2) / (a * b), a * b


def evaluate(F, y):
    res = {}
    n, npos = len(y), y.sum()
    M = npos * (n - npos)
    for m in MODELS:
        pooled, _ = auc(F["ranks"][m], y.astype(bool))
        num = den = 0.0
        for t, ix in F["tgt"].items():
            a, d = auc(F["ranks_t"][m][t], y[ix].astype(bool))
            if d:
                num += a * d
                den += d
        res[m] = dict(
            pooled=pooled,
            within=num / den if den else np.nan,
            between=(pooled * M - num) / (M - den) if M > den else np.nan,
            w=den / M if M else np.nan,
            ef_5=np.mean([y[F["topk"][m][t]["f5"]].mean()
                          / max(y[ix].mean(), 1e-12)
                          for t, ix in F["tgt"].items()]),
            hits_at_budget=np.mean([y[F["topk"][m][t][10]].sum()
                                    for t in F["tgt"]]))
    return res


def corrupt(y, fn, fp, rng):
    u = rng.random(len(y))
    out = y.copy()
    out[(y == 1) & (u < fn)] = 0
    out[(y == 0) & (u < fp)] = 1
    return out


def sweep(folds, FOLD, mult, draws, seed):
    fn, fp = min(FN * mult, 0.95), min(FP * mult, 0.95)
    rng = np.random.default_rng(seed)
    rows, disc = [], []
    for _ in range(draws):
        acc = {m: [] for m in MODELS}
        for fold in folds:
            y0 = FOLD[fold]["y"]
            y = corrupt(y0, fn, fp, rng)
            disc.append((y != y0).mean())
            r = evaluate(FOLD[fold], y)
            for m in MODELS:
                acc[m].append(r[m])
        rows.append({"%s_%s" % (m, k): pd.DataFrame(acc[m]).mean()[k]
                     for m in MODELS
                     for k in ("pooled", "within", "between", "w", "ef_5",
                               "hits_at_budget")})
    D = pd.DataFrame(rows)
    learners = [m for m in MODELS if m != "ReceptorPrior"]
    best = D[["%s_pooled" % m for m in learners]].max(axis=1)
    gap = D["ReceptorPrior_pooled"] - best
    return dict(mult=mult, fn=fn, fp=fp, discordance=float(np.mean(disc)),
                prior=D["ReceptorPrior_pooled"].mean(), best=best.mean(),
                gap=gap.mean(), gap_lo=np.percentile(gap, 2.5),
                gap_hi=np.percentile(gap, 97.5),
                inverted=int((gap > 0).sum()), draws=draws,
                rf_within=D["RandomForest_within"].mean(),
                w=D["ReceptorPrior_w"].mean(),
                prior_ef=D["ReceptorPrior_ef_5"].mean(),
                rf_ef=D["RandomForest_ef_5"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/predictions_T1_chembl")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--out", default="results/chembl_label_noise_sweep.csv")
    a = ap.parse_args()
    folds, FOLD = load(a.preds)
    rows = [sweep(folds, FOLD, m, a.draws, 10 + int(m * 10))
            for m in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)]
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
