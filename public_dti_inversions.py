#!/usr/bin/env python3
"""Summarise the public-benchmark results and tabulate pairwise inversions.

Every predictor is summarised over the same five seeds, so a stochastic model
is never compared with a single fit of another. Two inversions are
distinguished and must not be conflated:

  top-rank inversion  the model ranked first by pooled AUROC is not the model
                      ranked first by a screening measure;
  pairwise inversion  two models are ordered one way by pooled AUROC and the
                      other way by a screening measure.

A pairwise inversion is called seed-consistent when it holds at every
combination of one training draw of each model. That is an operational
criterion chosen after the results were seen, not a test: the draws differ only
in a training seed on one fixed test set, so a count of combinations is a
description of how stable the ordering is and not a significance statement.

Writes results/public_dti_summary.csv and results/public_dti_inversions.csv.
"""
import itertools
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MET = ["hits_at_budget", "precision_at_5", "ef_5"]
COLS = ["auc_pooled", "auc_within", "auc_between"] + MET
ORDER = ["TargetPrior", "MorganLogistic", "MorganRandomForest",
         "MorganHistGB", "DrugBAN"]
SHORT = {"TargetPrior": "prior", "MorganLogistic": "logistic",
         "MorganRandomForest": "forest", "MorganHistGB": "boosting",
         "DrugBAN": "DrugBAN"}


def per_seed(S, DB, ds, model):
    g = (DB[DB.dataset == ds] if model == "DrugBAN"
         else S[(S.dataset == ds) & (S.model == model)])
    g = g.sort_values("seed").reset_index(drop=True)
    # the prior and logistic regression are deterministic here and are stored
    # once; repeat the row so every pair is compared over the same five draws
    return pd.concat([g] * 5, ignore_index=True) if len(g) == 1 else g


def main():
    S = pd.read_csv(os.path.join(RES, "public_dti_seed_sweep.csv"))
    DB = pd.read_csv(os.path.join(RES, "drugban", "drugban_decomposition.csv"))
    summ, inv, draws = [], [], {}
    for ds in ("bindingdb", "biosnap"):
        g_of = {m: per_seed(S, DB, ds, m) for m in ORDER}
        draws.setdefault(ds, {m: (DB[DB.dataset == ds] if m == "DrugBAN"
                                  else S[(S.dataset == ds) & (S.model == m)])
                              .sort_values("seed").reset_index(drop=True)
                              for m in ORDER})
        for m in ORDER:
            g = g_of[m]
            row = dict(dataset=ds, model=m, n_seeds=int(g.seed.nunique()))
            for c in COLS:
                row[c] = float(g[c].mean())
                row[c + "_sd"] = float(g[c].std(ddof=1)) if g[c].nunique() > 1 else 0.0
            summ.append(row)
        for a, b in itertools.combinations(ORDER, 2):
            # Two independently trained models have no natural pairing of their
            # seeds -- DrugBAN's are 42-46 and the reference models' 0-4 -- so
            # every combination of one draw of each is compared, 25 where both
            # are stochastic and 5 or 1 where one or both are deterministic.
            ga, gb = draws[ds][a], draws[ds][b]
            combos = list(itertools.product(range(len(ga)), range(len(gb))))
            row = dict(dataset=ds, model_a=a, model_b=b,
                       pooled_a=float(ga.auc_pooled.mean()),
                       pooled_b=float(gb.auc_pooled.mean()),
                       n_combinations=len(combos))
            for c in MET:
                n = int(sum(
                    ((ga.auc_pooled[i] > gb.auc_pooled[j]) and
                     (ga[c][i] < gb[c][j])) or
                    ((gb.auc_pooled[j] > ga.auc_pooled[i]) and
                     (gb[c][j] < ga[c][i])) for i, j in combos))
                row["inverted_" + c] = n
            inv.append(row)
    SU = pd.DataFrame(summ); IN = pd.DataFrame(inv)
    SU.to_csv(os.path.join(RES, "public_dti_summary.csv"), index=False)
    IN.to_csv(os.path.join(RES, "public_dti_inversions.csv"), index=False)

    for ds in ("bindingdb", "biosnap"):
        print("\n== %s ==" % ds)
        d = SU[SU.dataset == ds].set_index("model")
        for m in ORDER:
            r = d.loc[m]
            print("  %-19s pooled %.4f+-%.4f  within %.4f+-%.4f  "
                  "actives/10 %.3f+-%.3f  EF@5%% %.3f+-%.3f"
                  % (SHORT[m], r.auc_pooled, r.auc_pooled_sd, r.auc_within,
                     r.auc_within_sd, r.hits_at_budget, r.hits_at_budget_sd,
                     r.ef_5, r.ef_5_sd))
        top_p = d.auc_pooled.idxmax()
        for c in MET:
            print("  top by pooled %s, by %s %s -- %s"
                  % (SHORT[top_p], c, SHORT[d[c].idxmax()],
                     "TOP-RANK INVERSION" if d[c].idxmax() != top_p
                     else "concordant"))
        q = IN[IN.dataset == ds]
        full = q[[(q[["inverted_" + c for c in MET]].loc[i]
                   == q.n_combinations.loc[i]).any() for i in q.index]]
        print("  pairs inverting at every combination: %d of 10" % len(full))
        for _, r in full.iterrows():
            print("     %-10s / %-10s  %s" % (SHORT[r.model_a], SHORT[r.model_b],
                  "  ".join("%s %d/%d" % (c, r["inverted_" + c],
                                          r.n_combinations) for c in MET)))
        print("     of these, pairs of two fitted learners: %d"
              % int((full.model_a != "TargetPrior").sum()))
        cells = q[["inverted_" + c for c in MET]].to_numpy()
        N = np.repeat(q.n_combinations.to_numpy()[:, None], len(MET), axis=1)
        print("     cells: %d at zero, %d at every combination, %d between"
              % ((cells == 0).sum(), (cells == N).sum(),
                 ((cells > 0) & (cells < N)).sum()))


if __name__ == "__main__":
    main()
