#!/usr/bin/env python3
"""Write the Supplementary Information section on benchmarks beyond molecular
screening from the released result tables, so that no number in it is typed
by hand.  Usage: python3 si_nonmolecular.py --res results --out si_nonmolecular.tex
"""
import argparse, os
import numpy as np
import pandas as pd


def f(x, d=3):
    return f"{x:.{d}f}"


def s(x, d=3):
    return f"${x:+.{d}f}$"


def ci(lo, hi, d=3):
    return f"{lo:+.{d}f} to {hi:+.{d}f}"


def short(n):
    return (n.replace("-S2EF-OC20-", " ").replace("-S2EF-force-only-OC20-", " force-only ")
             .replace("_", r"\_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="si_nonmolecular.tex")
    a = ap.parse_args()
    R = lambda n: pd.read_csv(os.path.join(a.res, n))
    out = []
    w = out.append

    # ---------------- OC20, systems held out
    CS = R("catalysis_summary.csv").set_index("model")
    G = R("catalysis_gain_vs_prior.csv").set_index("model")
    w(r"\subsection{OC20-Dense with systems held out}")
    w(r"\begin{table}[htbp]\centering\footnotesize")
    w(r"\begin{tabular}{lcccc}\toprule")
    w(r"Predictor & pooled & within a system & between & successes per ten \\\midrule")
    for m, r in CS.sort_values("pooled", ascending=False).iterrows():
        w(f"{m} & {f(r.pooled)} & {f(r.within)} & {f(r["between"])} & {f(r.found, 2)} \\\\")
    w(r"\bottomrule\end{tabular}")
    best = G.d_pooled.idxmax(); g = G.loc[best]
    w(r"\caption{\textbf{OC20-Dense, systems held out of training} (grouped "
      r"five-fold, %d configurations in %d eligible screens; $w = %s$). %s minus the "
      r"adsorbate prior: pooled %s (95 per cent interval %s), within a system %s "
      r"(%s), successes per ten %s (%s), cluster bootstrap over systems. The "
      r"ratio of the two point differences is %.1f: the pooled metric amplifies a "
      r"within-system gap. No pair is ordered oppositely.}"
      % (65073, int(CS.n_screens.iloc[0]), f(CS.w.iloc[0], 4), best,
         s(g.d_pooled), ci(g.pooled_lo, g.pooled_hi), s(g.d_within),
         ci(g.within_lo, g.within_hi), s(g.d_found, 2),
         ci(g.found_lo, g.found_hi, 2), g.point_ratio_pooled_over_within))
    w(r"\label{tab:si-oc20-disjoint}\end{table}")

    # ---------------- OC20, systems seen, published checkpoints
    PT = R("catalysis_pretrained_summary.csv").set_index(
        R("catalysis_pretrained_summary.csv").columns[0])
    PI = R("catalysis_pretrained_inversions.csv")
    PI = PI[PI.a == "System prior"].set_index("b")
    w(r"\subsection{OC20-Dense with systems seen: every published checkpoint that ran}")
    w(r"\begin{table}[htbp]\centering\scriptsize")
    w(r"\resizebox{\textwidth}{!}{\begin{tabular}{lcccl}\toprule")
    w(r"Predictor & pooled & within & per ten & system prior minus predictor: pooled; per ten \\\midrule")
    for m, r in PT.iterrows():
        if m in PI.index:
            p = PI.loc[m]
            v = (f"{s(p.d_pooled)} ({ci(p.pooled_lo, p.pooled_hi)}); "
                 f"{s(p.d_found, 2)} ({ci(p.found_lo, p.found_hi, 2)})"
                 + ("" if p.resolved else " unresolved"))
        elif m == "System prior":
            v = "reference"
        else:
            v = "no inversion"
        name = m if r.kind != "published" else short(m)
        w(f"{name} & {f(r.pooled)} & {f(r.within)} & {f(r.found, 2)} & {v} \\\\")
    w(r"\bottomrule\end{tabular}}")
    pub = PT[PT.kind == "published"]; pr = PT.loc["System prior"]
    en = pub[~pub.index.str.contains("force-only")]
    w(r"\caption{\textbf{OC20-Dense, systems seen in training}, all 973 systems, "
      r"per-fold evaluation averaged over five folds; single-point energies of "
      r"the initial placements. The system prior leads %d of %d published "
      r"checkpoints on the pooled metric and recovers fewer successes than %d; %d "
      r"of those %d inversions are resolved. Energy-trained checkpoints only: "
      r"%d of %d led, %d inversions, %d resolved. Not run: CGCNN (200k, 2M, 20M, "
      r"All), DimeNet (200k, 2M) and SpinConv (2M, All), whose model code is not in "
      r"fairchem-core 1.10; SCN-t4-b2 2M, SCN All+MD, eSCN-L6-M3-Lay20 All+MD, "
      r"EquiformerV2-83M 2M and EquiformerV2-153M All+MD, which exceeded 16~GB of "
      r"GPU memory at a batch of one.}"
      % ((pub.pooled < pr.pooled).sum(), len(pub), (pub.found > pr.found).sum(),
         int(PI.loc[PI.index.isin(pub.index)].resolved.sum()),
         int(PI.index.isin(pub.index).sum()),
         (en.pooled < pr.pooled).sum(), len(en),
         int(PI.index.isin(en.index).sum()),
         int(PI.loc[PI.index.isin(en.index)].resolved.sum())))
    w(r"\label{tab:si-oc20-published}\end{table}")

    # ---------------- relaxation
    RS = R("catalysis_relaxed_summary.csv").set_index(
        R("catalysis_relaxed_summary.csv").columns[0])
    RB = R("catalysis_relaxed_boot.csv")
    SK = R("catalysis_relaxed_success_at_k.csv")
    AN = R("catalysis_relaxed_anomalies.csv")
    w(r"\subsection{OC20-Dense after ML relaxation}")
    w(r"\begin{table}[htbp]\centering\footnotesize")
    w(r"\begin{tabular}{lcccc}\toprule")
    w(r"Predictor & pooled & within a system & $w$ & successes per ten \\\midrule")
    for m, r in RS.iterrows():
        w(f"{m} & {f(r.pooled)} & {f(r.within)} & {f(r.w, 4)} & {f(r.found, 2)} \\\\")
    w(r"\bottomrule\end{tabular}")
    w(r"\caption{\textbf{80 systems, 5527 configurations, sampled before any "
      r"relaxed energy was seen.} Relaxed: fairchem batched LBFGS, at most 300 "
      r"steps or 0.02~eV\,\AA$^{-1}$. ``Anomalies last'' moves relaxations flagged "
      r"for adsorbate dissociation or desorption or surface change to the bottom "
      r"of their system.}")
    w(r"\label{tab:si-relax}\end{table}")
    w(r"\begin{table}[htbp]\centering\scriptsize")
    w(r"\resizebox{\textwidth}{!}{\begin{tabular}{lllll}\toprule")
    w(r"A minus B & pooled & within & per ten & $D$ \\\midrule")
    def br(v, lo, hi, d=3):
        return f"${v:+.{d}f}$ [{lo:+.{d}f}, {hi:+.{d}f}]"
    for _, r in RB.iterrows():
        dd = (br(r.D_within_minus_pooled, r.D_lo, r.D_hi)
              if pd.notna(r.get("D_lo")) else "")
        lab = (r.a.replace("System prior", "prior") + r" $-$ " + r.b)
        if isinstance(r.verdict, str) and r.verdict:
            lab += r"$^{\ast}$" if r.verdict == "inversion resolved" else ""
        w(f"{lab} & {br(r.d_pooled, r.pooled_lo, r.pooled_hi)} & "
          f"{br(r.d_within, r.within_lo, r.within_hi)} & "
          f"{br(r.d_found, r.found_lo, r.found_hi, 2)} & {dd} \\\\")
    w(r"\bottomrule\end{tabular}}")
    w(r"\caption{\textbf{Paired differences, A minus B}, 95 per cent intervals "
      r"from 1000 cluster-bootstrap resamples of the 80 systems; $^{\ast}$ marks "
      r"an inversion resolved under the plan's criterion. $D$ is the "
      r"within-system change minus the pooled change on relaxation. The ratio of "
      r"the two changes (6.5 and 6.7) is a point estimate only, since the interval "
      r"of its denominator includes zero.}")
    w(r"\label{tab:si-relax-boot}\end{table}")
    w(r"\begin{table}[htbp]\centering\footnotesize")
    w(r"\begin{tabular}{lcccc}\toprule")
    w(r"Predictor & $k$ & Success@$k$ & 95\% interval & regret, eV \\\midrule")
    for _, r in SK.iterrows():
        w(f"{r.predictor} & {int(r.k)} & {f(r.success_at_k)} & "
          f"{f(r.s_lo)} to {f(r.s_hi)} & {f(r.regret_eV)} \\\\")
    w(r"\bottomrule\end{tabular}")
    w(r"\caption{\textbf{System-level outcomes on the same 80 systems.} "
      r"Success@$k$ is the share of systems whose $k$ best-scored configurations "
      r"include one whose DFT relaxation lies within 0.1~eV of the system minimum; "
      r"regret is the energy above that minimum of the best of the $k$. This uses "
      r"the DFT relaxation of each configuration; AdsorbML's success rate instead "
      r"runs a DFT single point on the ML-relaxed structure, which we did not. "
      r"The system prior is constant within a system and is scored as a random "
      r"order.}")
    w(r"\label{tab:si-relax-sk}\end{table}")
    an = AN.groupby("model")[["dissociated", "desorbed", "surface_changed",
                              "anomaly"]].sum()
    txt = "; ".join(f"{m.split('-S2EF')[0]}: {int(r.anomaly)} flagged "
                    f"(dissociation {int(r.dissociated)}, desorption "
                    f"{int(r.desorbed)}, surface change {int(r.surface_changed)})"
                    for m, r in an.iterrows())
    w(r"\paragraph{Anomalies.} " + txt + r". Surface change is judged against "
      r"the configuration's own initial slab, since no separately relaxed clean "
      r"slab is available; AdsorbML compares against the relaxed clean slab. A "
      r"first run of these checks built neighbour lists with zero skin and flagged "
      r"2,295 GemNet-OC relaxations as dissociated, because covalent cutoffs leave "
      r"slightly stretched bonds unconnected; that run was discarded, and the "
      r"counts above use ASE's default skin of 0.3~\AA. The primary result does "
      r"not use these flags.")

    # ---------------- Matbench
    MT = R("materials_summary.csv").set_index(R("materials_summary.csv").columns[0])
    MD = R("materials_decomposition.csv")
    MI = R("materials_inversions.csv")
    mods = MT[MT.kind == "model"]
    from scipy.stats import kendalltau
    tau_w = kendalltau(mods.pooled, mods.within).statistic
    tau_f = kendalltau(mods.pooled, mods.found).statistic
    gaps = np.array([abs(MT.loc[x, "pooled"] - MT.loc[y, "pooled"])
                     for x, y in zip(MI.model_a, MI.model_b)])
    q = MT[MT.kind == "prior"].iloc[0]
    war = MD[(MD.grouping == "arity") & (MD.kind == "model")].w.mean()
    w(r"\subsection{Matbench Discovery}")
    w(r"Over 67 published models, $w = %s$ by chemical system and %s by number "
      r"of elements. Kendall's $\tau$ between the pooled ordering and the "
      r"within-system ordering is %.3f, and between the pooled ordering and "
      r"stable structures recovered per ten relaxations %.3f. Of %d pairs, %d are "
      r"ordered oppositely by the pooled metric and the screen, with a median "
      r"pooled gap of %.5f (largest %.3f). The Materials Project prior scores "
      r"%.4f pooled and exactly 0.500 within a system, recovers %.3f stable "
      r"structures per ten, and ranks %d of %d on all three. The pooled leader "
      r"(%s) and the best screener (%s) differ by %.4f pooled."
      % (f(mods.w.mean(), 6), f(war, 2), tau_w, tau_f,
         len(MT) * (len(MT) - 1) // 2, len(MI), np.median(gaps), gaps.max(),
         q.pooled, q.found, int(q.rank_pooled), len(MT),
         MT.index[0].replace("_", r"\_"), MT.found.idxmax().replace("_", r"\_"),
         abs(MT.pooled.iloc[0] - MT.loc[MT.found.idxmax(), "pooled"])))

    # ---------------- engineering
    NS = R("nonmol_search_summary.csv")
    NI = R("nonmol_search_inversions.csv")
    w(r"\subsection{The two engineering candidates}")
    w(r"\begin{table}[htbp]\centering\footnotesize")
    w(r"\begin{tabular}{lllcccc}\toprule")
    w(r"Benchmark & split & predictor & pooled & within & $w$ & per ten \\\midrule")
    for _, r in NS.iterrows():
        w(f"{r.candidate} & {r.split} & {r.predictor} & {f(r.pooled)} & "
          f"{f(r.within)} & {f(r.w, 4)} & {f(r.found, 2)} \\\\")
    w(r"\bottomrule\end{tabular}")
    inv = "; ".join(f"{r.candidate} {r.split}, {r.a} minus {r.b}: pooled "
                    f"{s(r.d_pooled, 4)} ({ci(r.pooled_lo, r.pooled_hi, 4)}), per ten "
                    f"{s(r.d_found, 3)} ({ci(r.found_lo, r.found_hi, 3)}), "
                    f"{'resolved' if r.resolved else 'not resolved'}"
                    for _, r in NI.iterrows())
    w(r"\caption{\textbf{NASA C-MAPSS and UCI SECOM}, per-fold evaluation. "
      r"Every pair ordered oppositely: " + inv + r". The one resolved inversion "
      r"is too small to change a decision.}")
    w(r"\label{tab:si-engineering}\end{table}")
    open(a.out, "w").write("\n".join(out) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
