#!/usr/bin/env python3
"""Is a pairwise rank inversion predicted by the decomposition or by the model?

Every inversion among the paper's five original predictors on the two public
benchmarks involves random forest, which leaves open whether the effect belongs
to the metric or to how random forests score. Four further model families are
added here (public_dti_families.py) and two questions are asked of the nine.

The rule is fixed before the extra families are run. Since w is below 0.002 on
both benchmarks a pooled AUROC is almost exactly the between-target term, while
a per-target screen is ordered by the within-target one, so a pair should
inverted exactly when the two terms order it oppositely:

    invert(a, b)  <=>  sign(between_a - between_b) != sign(within_a - within_b)

Writes results/public_dti_nine.csv (the summary), results/public_dti_rule.csv
(one row per pair) and figS10.png (within against between, where the rule is
the geometry: any two points with one up and to the left of the other invert).
"""
import itertools
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MET = ["hits_at_budget", "precision_at_5", "ef_5"]
ORDER = ["TargetPrior", "MorganNaiveBayes", "MorganLogistic", "MorganLinearSVM",
         "MorganRandomForest", "MorganExtraTrees", "MorganHistGB", "MorganMLP",
         "DrugBAN"]
SHORT = dict(zip(ORDER, ["prior", "naive Bayes", "logistic", "linear SVM",
                         "forest", "extra trees", "boosting", "MLP", "DrugBAN"]))


def load():
    F = pd.read_csv(os.path.join(RES, "public_dti_families.csv"))
    S = pd.read_csv(os.path.join(RES, "public_dti_seed_sweep.csv"))
    D = pd.read_csv(os.path.join(RES, "drugban", "drugban_decomposition.csv"))
    def draws(ds, m):
        if m == "DrugBAN":
            g = D[D.dataset == ds]
        elif m in set(F.model):
            g = F[(F.dataset == ds) & (F.model == m)]
        else:
            g = S[(S.dataset == ds) & (S.model == m)]
        return g.sort_values("seed").reset_index(drop=True)
    return draws


def main():
    draws = load()
    summ, pairs = [], []
    for ds in ("bindingdb", "biosnap"):
        g_of = {m: draws(ds, m) for m in ORDER}
        for m in ORDER:
            g = g_of[m]
            row = dict(dataset=ds, model=m, n_draws=len(g))
            for c in ["auc_pooled", "auc_within", "auc_between"] + MET:
                row[c] = float(g[c].mean())
                row[c + "_sd"] = float(g[c].std(ddof=1)) if g[c].nunique() > 1 else 0.0
            summ.append(row)
        for a, b in itertools.combinations(ORDER, 2):
            ga, gb = g_of[a], g_of[b]
            combos = list(itertools.product(range(len(ga)), range(len(gb))))
            row = dict(dataset=ds, model_a=a, model_b=b, n_combinations=len(combos))
            full = False
            for c in MET:
                n = int(sum(
                    ((ga.auc_pooled[i] > gb.auc_pooled[j]) and (ga[c][i] < gb[c][j])) or
                    ((gb.auc_pooled[j] > ga.auc_pooled[i]) and (gb[c][j] < ga[c][i]))
                    for i, j in combos))
                row["inverted_" + c] = n
                full |= n == len(combos)
            row["observed"] = bool(full)
            row["predicted"] = bool(
                (ga.auc_between.mean() > gb.auc_between.mean())
                != (ga.auc_within.mean() > gb.auc_within.mean()))
            row["has_forest"] = "RandomForest" in a or "RandomForest" in b
            pairs.append(row)
    SU, PR = pd.DataFrame(summ), pd.DataFrame(pairs)
    SU.to_csv(os.path.join(RES, "public_dti_nine.csv"), index=False)
    PR.to_csv(os.path.join(RES, "public_dti_rule.csv"), index=False)

    for ds in ("bindingdb", "biosnap"):
        q = PR[PR.dataset == ds]
        obs = q[q.observed]
        print("\n== %s ==" % ds)
        print("  %d pairs; %d invert at every combination, %d of them with no "
              "random forest" % (len(q), len(obs), int((~obs.has_forest).sum())))
        print("  the rule reproduces %d of %d"
              % (int((q.predicted == q.observed).sum()), len(q)))
        for _, r in q[q.predicted != q.observed].iterrows():
            print("     misses %s / %s (predicted %s, observed %s)"
                  % (SHORT[r.model_a], SHORT[r.model_b], r.predicted, r.observed))
    figure(SU)
    return SU, PR



def place_labels(ax, texts, pts, pad=1.4):
    """Put each point label where it collides with nothing already placed.

    The two panels have different geometry, so one hand-tuned offset per model
    cannot serve both. Each label is tried at eight offsets in order of
    preference and keeps the first that clears every point marker, every label
    already placed and the axes edges; if none clears, the least-overlapping
    one is kept.
    """
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    CAND = [(4, 3, "left"), (-4, 3, "right"), (4, -8, "left"),
            (-4, -8, "right"), (4, 8, "left"), (-4, 8, "right"),
            (0, 9, "center"), (0, -11, "center")]
    pix = [ax.transData.transform(p) for p in pts]
    taken, lim = [], ax.get_window_extent()

    def grow(bb):
        return bb.expanded(1.0 + pad / max(bb.width, 1),
                           1.0 + pad / max(bb.height, 1))

    for t in texts:
        best, best_cost = None, None
        for dx, dy, ha in CAND:
            t.set_position((dx, dy))
            t.set_ha(ha)
            fig.canvas.draw()
            bb = grow(t.get_window_extent(rend))
            cost = sum(bb.overlaps(o) for o in taken) * 10
            cost += sum(bb.x0 <= px <= bb.x1 and bb.y0 <= py <= bb.y1
                        for px, py in pix) * 10
            cost += 0 if lim.contains(bb.x0, bb.y0) and lim.contains(bb.x1, bb.y1) else 3
            if best_cost is None or cost < best_cost:
                best, best_cost = (dx, dy, ha), cost
            if cost == 0:
                break
        t.set_position(best[:2])
        t.set_ha(best[2])
        fig.canvas.draw()
        taken.append(grow(t.get_window_extent(rend)))


def figure(SU, out=None):
    """within against between for the nine predictors: the rule as geometry."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                         "axes.linewidth": 0.8})
    fig, ax = plt.subplots(1, 2, figsize=(7.09, 3.1))
    panels = []
    for k, (ds, name) in enumerate((("bindingdb", "BindingDB"),
                                    ("biosnap", "BioSNAP"))):
        A = ax[k]
        d = SU[SU.dataset == ds].set_index("model")
        xs = [d.loc[m, "auc_between"] for m in ORDER]
        ys = [d.loc[m, "auc_within"] for m in ORDER]
        # every up-and-to-the-left pair inverts, so shade that relation once
        for i, j in itertools.combinations(range(len(ORDER)), 2):
            if (xs[i] > xs[j]) != (ys[i] > ys[j]):
                A.plot([xs[i], xs[j]], [ys[i], ys[j]], color="#cc4125",
                       lw=0.5, alpha=0.35, zorder=1)
        A.scatter(xs, ys, s=34, color="#1f4e79", zorder=3, edgecolor="white",
                  linewidth=0.7)
        # labels are placed by search, because the two panels crowd differently
        texts = [A.annotate(SHORT[m], xy=(x, y), xytext=(4, 3), fontsize=6.4,
                            textcoords="offset points", ha="left", zorder=4)
                 for m, x, y in zip(ORDER, xs, ys)]
        A.set_xlabel("between-target AUROC")
        if k == 0:
            A.set_ylabel("within-target AUROC")
        A.annotate(name, xy=(0.03, 0.97), xycoords="axes fraction",
                   fontsize=7.6, va="top")
        A.margins(0.16)
        panels.append((A, texts, list(zip(xs, ys))))
        for sp in ("top", "right"):
            A.spines[sp].set_visible(False)
        A.tick_params(length=2.5, width=0.8)
    fig.tight_layout()
    for A, texts, pts in panels:
        place_labels(A, texts, pts)
    for k, A in enumerate(ax):
        A.annotate("ab"[k], xy=(0.0, 1.0), xycoords="axes fraction",
                   xytext=(-26, 6), textcoords="offset points",
                   fontsize=10, fontweight="bold", va="bottom", ha="left")
    p = out or os.path.join(HERE, "figS10.png")
    fig.savefig(p, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("\nwrote %s" % p)


if __name__ == "__main__":
    main()
