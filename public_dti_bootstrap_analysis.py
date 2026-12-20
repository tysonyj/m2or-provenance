"""Target-level bootstrap uncertainty on the inversion counts and the rule.

Reads results/public_dti_bootstrap.csv (1000 cluster-bootstrap replicates over
targets, every model's fitted scores held fixed) and asks, for every model
pair: how often does the inversion reproduce when the test targets are
resampled, and are the pairs the sign test misses uncertain or decoupled?
"""
import itertools
import numpy as np
import pandas as pd

# A tie is not an inversion. Writing the test as (d > 0) != (dpo > 0) makes a
# zero difference count as "negative", so a replicate where two models score
# identically on a screening measure was recorded as inverted whenever the
# pooled difference was positive, and as not inverted whenever it was
# negative -- the verdict then depended on which model was named first. Ties
# are common here: two tree ensembles can return the same actives per ten
# assays on every resampled target set. The screening measures are means over
# a small number of screens, so exact equality is meaningful and is tested
# against a tolerance rather than by ==.
EPS = 1e-12


def inverted(d_screen, d_pooled):
    """True where the two differences are opposite in sign, ties excluded."""
    d_screen = np.asarray(d_screen, dtype=float)
    d_pooled = np.asarray(d_pooled, dtype=float)
    return (((d_screen > EPS) & (d_pooled < -EPS))
            | ((d_screen < -EPS) & (d_pooled > EPS)))

B = pd.read_csv("results/public_dti_bootstrap.csv")
P = pd.read_csv("results/public_dti_nine.csv")          # five-seed means
# The bootstrap is conditional on ONE fitted instance of each model, so its
# own point estimate is the replicate mean, not the five-seed mean. Both are
# reported: the interval belongs to the first, the paper's tables to the second.
PT1 = B.groupby(["dataset", "model"]).mean(numeric_only=True).reset_index()
MEAS = ["hits_at_budget", "precision_at_5", "ef_5"]
rows, exc = [], []

for ds, g in B.groupby("dataset"):
    pt = P[P.dataset == ds].set_index("model")
    piv = {m: gg.set_index("replicate") for m, gg in g.groupby("model")}
    models = [m for m in pt.index if m in piv]
    for a, b in itertools.combinations(models, 2):
        dwi_pt = pt.loc[a, "auc_within"] - pt.loc[b, "auc_within"]
        dbe_pt = pt.loc[a, "auc_between"] - pt.loc[b, "auc_between"]
        predicted = bool(inverted(dwi_pt, dbe_pt))
        A, Bb = piv[a], piv[b]
        dwi = (A["auc_within"] - Bb["auc_within"]).to_numpy()
        dpo = (A["auc_pooled"] - Bb["auc_pooled"]).to_numpy()
        # sign stability of the two terms that drive the prediction
        pred_rep = inverted(dwi, A["auc_between"] - Bb["auc_between"])
        # stability is agreement with the point-estimate prediction, so a pair
        # predicted NOT to invert is stable when the two signs keep agreeing
        pred_frac = float(np.mean(pred_rep == predicted))
        for k in MEAS:
            d = (A[k] - Bb[k]).to_numpy()
            inv = inverted(d, dpo)
            lo, hi = np.percentile(d, [2.5, 97.5])
            obs = bool(inverted(pt.loc[a, k] - pt.loc[b, k],
                                pt.loc[a, "auc_pooled"]
                                - pt.loc[b, "auc_pooled"]))
            rows.append(dict(dataset=ds, model_a=a, model_b=b, measure=k,
                             predicted=predicted, observed_inverted=obs,
                             frac_inverted=float(inv.mean()),
                             frac_tied=float(np.mean((np.abs(d) <= EPS)
                                                     | (np.abs(dpo) <= EPS))),
                             pred_sign_stable=pred_frac,
                             delta_five_seed=pt.loc[a, k] - pt.loc[b, k],
                             delta_one_fit=float(np.mean(d)),
                             ci_lo=lo, ci_hi=hi,
                             ci_excludes_zero=bool(lo > 0 or hi < 0)))
            if predicted and not obs:
                exc.append(rows[-1])

R = pd.DataFrame(rows)
R.to_csv("results/public_dti_bootstrap_pairs.csv", index=False)
print(f"wrote results/public_dti_bootstrap_pairs.csv  ({len(R)} pair-by-measure cells)")

print("\n=== sign stability of the two terms the test uses ===")
for ds, g in R.groupby("dataset"):
    u = g.drop_duplicates(["model_a", "model_b"])
    print(f"  {ds:10s} the point-estimate prediction is reproduced in >=95% of "
          f"replicates for {int((u.pred_sign_stable >= 0.95).sum())} of "
          f"{len(u)} pairs, >=50% for "
          f"{int((u.pred_sign_stable >= 0.50).sum())}; median "
          f"{u.pred_sign_stable.median():.3f}")
    inv = u[u.predicted]
    print(f"  {'':10s}   of the {len(inv)} pairs predicted to invert: "
          f">=95% {int((inv.pred_sign_stable >= 0.95).sum())}, "
          f">=50% {int((inv.pred_sign_stable >= 0.50).sum())}, median "
          f"{inv.pred_sign_stable.median():.3f}")

print("\n=== how often each observed inversion reproduces ===")
for ds, g in R.groupby("dataset"):
    o = g[g.observed_inverted]
    print(f"  {ds:10s} {len(o)} inverted cells; reproduced in >=95% of "
          f"replicates: {int((o.frac_inverted >= 0.95).sum())}; "
          f">=50%: {int((o.frac_inverted >= 0.50).sum())}; "
          f"median {o.frac_inverted.median():.3f}")

print("\n=== the pairs the sign test misses: uncertainty or decoupling? ===")
# the misses are pairs the test did not predict that nonetheless inverted on a
# screening measure, so the question is whether that screening difference is
# resolved away from zero under target resampling
RULE = pd.read_csv("results/public_dti_rule.csv")
miss = RULE[RULE.observed != RULE.predicted]
print(f"  {len(miss)} pairs over both benchmarks "
      f"({', '.join(f'{d}: {len(g)}' for d, g in miss.groupby('dataset'))})")
E = []
for _, q in miss.iterrows():
    sub = R[(R.dataset == q.dataset) & (R.model_a == q.model_a)
            & (R.model_b == q.model_b)]
    print(f"\n  {q.dataset}  {q.model_a} vs {q.model_b}"
          f"   (predicted {bool(q.predicted)}, observed {bool(q.observed)})")
    for _, r in sub.iterrows():
        tag = "INVERTS" if r.observed_inverted else "follows "
        verdict = ("unresolved, interval includes 0" if not r.ci_excludes_zero
                   else "resolved away from 0")
        print(f"    {r.measure:15s} {tag}  one-fit {r.delta_one_fit:+.4f}  "
              f"five-seed {r.delta_five_seed:+.4f}  "
              f"95% CI [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  inverts in "
              f"{r.frac_inverted*100:5.1f}% of replicates  {verdict}")
        if r.observed_inverted:
            E.append(dict(r))
E = pd.DataFrame(E)
E.to_csv("results/public_dti_bootstrap_exceptions.csv", index=False)
n_un = int((~E.ci_excludes_zero).sum())
print(f"\n  of the {len(E)} inverting cells inside those pairs, {n_un} have a "
      f"95% interval spanning zero and {len(E)-n_un} are resolved")
print(f"  wrote results/public_dti_bootstrap_exceptions.csv")
