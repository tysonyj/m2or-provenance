"""Does label noise that varies between targets produce the top-rank inversion?

The companion script, label_noise_injection.py, corrupts the ChEMBL kinase
panel's test labels at one flip rate for every record. That is the case the
theory covers: class-conditional noise drawn independently of the score
attenuates every model's AUROC by one common factor, so a difference between
two models cannot change sign while alpha + beta < 1. A reader is entitled to
reply that M2OR's noise is not like that -- the measured per-receptor
discordance runs from 0.000 to 0.692 -- and that noise concentrated on the
receptors where a learner is strongest would damage the learner and leave a
target-only prior untouched. The immunity argument does not cover that case.

This script tests it. Each target gets its own flip rates, drawn so that their
mean is M2OR's measured asymmetry and their spread is M2OR's measured
between-receptor spread, and the same panel is scored again. Two allocations:

  random       the per-target rate is drawn independently of the predictions,
               which is heterogeneous noise with no adversarial structure;
  adversarial  the highest rates go to the targets where the learners' clean
               within-target AUROC most exceeds the prior's 0.500, which is
               where corruption costs a learner most and the prior nothing.

Nothing is refitted and no score is touched; only test labels move, as in the
companion script. Writes results/chembl_label_noise_heterogeneous.csv.
"""
import argparse
import numpy as np
import pandas as pd

import label_noise_injection as base

FN, FP = base.FN, base.FP          # 0.339, 0.090, measured on M2OR
MODELS = base.MODELS
LEARNERS = [m for m in MODELS if m != "ReceptorPrior"]


def measured_spread(path="results/M2OR_receptor_reliability.csv", min_cmp=10):
    """Relative between-receptor spread of the measured discordance rate.

    Receptors with at least `min_cmp` cross-source comparisons. The spread is
    not corrected for sampling noise in the per-receptor estimate, so it is an
    upper bound on the true between-receptor variation: the test below is
    harder than the data warrant, which is the direction we want.
    """
    d = pd.read_csv(path)
    r = d.loc[d.n_cmp >= min_cmp, "rate"]
    return float(r.mean()), float(r.std()), int(len(r))


def beta_multipliers(n, rel_sd, rng):
    """n multipliers with mean 1 and relative standard deviation `rel_sd`.

    Drawn from a Beta scaled to mean 1; a Beta is used rather than a lognormal
    because a flip rate is bounded, and the moment match fixes both moments.
    """
    m = 0.5                                   # a Beta mean, rescaled below
    sd = rel_sd * m
    kappa = m * (1 - m) / sd ** 2 - 1
    if kappa <= 0:                            # spread too large for a Beta
        kappa = 1e-3
    x = rng.beta(m * kappa, (1 - m) * kappa, size=n)
    return x / m


def clean_within_gap(F):
    """Per target, how far the best learner's within-target AUROC beats 0.500.

    This is what the adversarial allocation targets: the prior scores exactly
    0.500 within every target by construction, so a target where a learner is
    far above chance is a target where corrupting the labels can only cost the
    learner.
    """
    gap = {}
    for t, ix in F["tgt"].items():
        best = 0.0
        for m in LEARNERS:
            a, d = base.auc(F["ranks_t"][m][t], F["y"][ix].astype(bool))
            if d and np.isfinite(a):
                best = max(best, a - 0.5)
        gap[t] = best
    return gap


def corrupt_by_target(F, rates, rng):
    y = F["y"].copy()
    for t, ix in F["tgt"].items():
        fn, fp = rates[t]
        u = rng.random(len(ix))
        yy = y[ix]
        yy = np.where((yy == 1) & (u < fn), 0, yy)
        yy = np.where((yy == 0) & (u < fp), 1, yy)
        y[ix] = yy
    return y


def draw_rates(F, mult, rel_sd, allocation, rng, gaps):
    ts = list(F["tgt"])
    mu = beta_multipliers(len(ts), rel_sd, rng)
    if allocation == "adversarial":
        # the largest multiplier to the target with the largest clean gap
        order = np.argsort([-gaps[t] for t in ts])
        mu = np.sort(mu)[::-1][np.argsort(order)]
    return {t: (min(FN * mult * mu[i], 0.95), min(FP * mult * mu[i], 0.95))
            for i, t in enumerate(ts)}


def sweep(folds, FOLD, mult, rel_sd, allocation, draws, seed):
    rng = np.random.default_rng(seed)
    gaps = {f: clean_within_gap(FOLD[f]) for f in folds}
    rows, disc, sds = [], [], []
    for _ in range(draws):
        acc = {m: [] for m in MODELS}
        for fold in folds:
            F = FOLD[fold]
            rates = draw_rates(F, mult, rel_sd, allocation, rng, gaps[fold])
            y0 = F["y"]
            y = corrupt_by_target(F, rates, rng)
            disc.append((y != y0).mean())
            sds.append(np.std([r[0] for r in rates.values()]))
            r = base.evaluate(F, y)
            for m in MODELS:
                acc[m].append(r[m])
        rows.append({"%s_%s" % (m, k): pd.DataFrame(acc[m]).mean()[k]
                     for m in MODELS
                     for k in ("pooled", "within", "between", "w", "ef_5",
                               "hits_at_budget")})
    D = pd.DataFrame(rows)
    best = D[["%s_pooled" % m for m in LEARNERS]].max(axis=1)
    gap = D["ReceptorPrior_pooled"] - best
    best_hits = D[["%s_hits_at_budget" % m for m in LEARNERS]].max(axis=1)
    return dict(allocation=allocation, mult=mult, rel_sd=rel_sd,
                mean_fn=FN * mult, discordance=float(np.mean(disc)),
                sd_fn_between_targets=float(np.mean(sds)),
                prior=D["ReceptorPrior_pooled"].mean(), best=best.mean(),
                gap=gap.mean(), gap_lo=np.percentile(gap, 2.5),
                gap_hi=np.percentile(gap, 97.5),
                inverted=int((gap > 0).sum()), draws=draws,
                prior_hits=D["ReceptorPrior_hits_at_budget"].mean(),
                best_hits=best_hits.mean(),
                screen_inverted=int(
                    (D["ReceptorPrior_hits_at_budget"] > best_hits).sum()),
                w=D["ReceptorPrior_w"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/predictions_T1_chembl")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--out",
                    default="results/chembl_label_noise_heterogeneous.csv")
    a = ap.parse_args()
    mean, sd, n = measured_spread()
    rel_sd = sd / mean
    print("M2OR per-receptor discordance over %d receptors with >= 10 "
          "comparisons: mean %.4f, sd %.4f, relative spread %.3f"
          % (n, mean, sd, rel_sd))
    folds, FOLD = base.load(a.preds)
    rows = []
    for allocation in ("random", "adversarial"):
        for mult in (1.0, 1.5, 2.0):
            r = sweep(folds, FOLD, mult, rel_sd, allocation, a.draws,
                      1000 + int(mult * 10) + (0 if allocation == "random"
                                               else 5))
            rows.append(r)
            print("  %-11s x%.1f  discordance %.3f  prior %.4f  best %.4f  "
                  "gap %+.4f  pooled inversions %d/%d  screen inversions %d/%d"
                  % (allocation, mult, r["discordance"], r["prior"],
                     r["best"], r["gap"], r["inverted"], r["draws"],
                     r["screen_inverted"], r["draws"]))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
