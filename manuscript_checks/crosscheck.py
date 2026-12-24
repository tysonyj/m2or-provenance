#!/usr/bin/env python3
"""Every number that appears in both the manuscript and the SI must agree.

The two files are written from the same released tables but by different
hands, so this pulls each shared quantity out of both and compares them.
Rebuilt after the working container was replaced.
"""
import os, re, sys

MS = os.path.dirname(os.path.abspath(__file__))
MAIN = open(os.path.join(MS, "main5.tex")).read()
SI = open(os.path.join(MS, "si4.tex")).read()
for extra in ("si_nonmolecular_tables.tex", "tabS1.tex", "tabS2.tex", "tabS3.tex"):
    try:
        SI += "\n" + open(os.path.join(MS, extra)).read()
    except OSError:
        pass

flat = lambda t: re.sub(r"\s+", " ", t)
MAINF, SIF = flat(MAIN), flat(SI)
FAIL, N = [], 0


def both(label, s, si=None):
    """`s` must appear in the manuscript and `si or s` in the SI."""
    global N
    N += 1
    a, b = flat(s) in MAINF, flat(si or s) in SIF
    if not (a and b):
        FAIL.append(f"{label}: {'main' if not a else 'SI'} is missing "
                    f"{(si or s) if a else s!r}")


def only_main(label, s):
    global N
    N += 1
    if flat(s) not in MAINF:
        FAIL.append(f"{label}: the manuscript is missing {s!r}")


def nowhere(label, pattern, where="both"):
    global N
    N += 1
    hits = []
    if where in ("both", "main") and re.search(pattern, MAINF):
        hits.append("main")
    if where in ("both", "si") and re.search(pattern, SIF):
        hits.append("SI")
    if hits:
        FAIL.append(f"{label}: {pattern} still appears in {', '.join(hits)}")


# weights, shared between the text and the SI tables
both("M2OR T1 weight", "0.0033")
both("OC20 weight, all systems", "$w = 0.0010$", "0.0010")
both("OC20 weight, relaxation subset", "$w = 0.0124$", "0.0124")
both("Matbench weight", "0.000026")

# the catalysis figures
both("OC20 prior pooled", "0.800")
both("OC20 group-disjoint pooled gain", "0.091")
both("OC20 group-disjoint within gain", "0.023")
both("OC20 amplification", "3.9")
both("relaxation: within-minus-pooled, GemNet-OC", "$+0.275$", "0.275")
both("relaxation: within-minus-pooled, EquiformerV2", "$+0.303$", "0.303")
both("relaxation: successes per ten before and after", "4.39")
both("published checkpoints", "24")
both("inversions among them", "23")

# the molecular panels
both("BindingDB prior pooled", "0.900")
both("BindingDB compression", "6.6")
both("certified-subset lead", "+0.044", "0.044")
both("T3 fold-averaging residual", "0.044", "0.0441")
both("Matbench concordance", "0.94")
both("Matbench models", "67")

# corrections that must hold in both files
both("OC20 success criterion",
     "lowest reference DFT-relaxed energy available for that system",
     "lowest reference DFT-relaxed energy available for that system")
only_main("the reference minimum is not claimed to be global",
          "not a proven global minimum")
only_main("the two convergences are distinguished", "DFT-converged")
only_main("SECOM is named as giving no resolved inversion",
          "SECOM no resolved inversion")
both("intervals are primary ones",
     "The primary intervals throughout this paper are individual ones",
     "The primary intervals in this paper are individual ones")

# wording that must be gone
nowhere("stale panel reference to the identity figure",
        r"which is Figure~\\ref\{fig:decomp\}b", "main")
nowhere("colloquial leftovers",
        r"\b(blows up|throw away|knows no chemistry|within-target job|"
        r"the screening side is firm)\b")
nowhere("the superseded reproduction claim",
        r"reproduces their released tables value for value\.", "si")

# ------------------------------------------------- recomputed from the tables
# These three were each stated wrongly in a draft, so each is now recomputed
# from the released file rather than compared between the two documents.
RES = "/home/claude/m2or-provenance/results"
try:
    import pandas as pd
except ImportError:
    pd = None

if pd is not None and os.path.isdir(RES):
    N += 1
    inv = pd.read_csv(os.path.join(RES, "public_dti_inversions.csv"))
    meas = ["inverted_hits_at_budget", "inverted_precision_at_5",
            "inverted_ef_5"]
    seedwise = inv[(inv[meas].eq(inv.n_combinations, axis=0)).any(axis=1)]
    with_rf = seedwise.apply(
        lambda r: "RandomForest" in r.model_a + r.model_b, axis=1).sum()
    if not (len(seedwise) == 6 and with_rf == 5
            and "Five of the six seed-consistent inverting pairs" in MAIN):
        FAIL.append(f"seed-consistent inverting pairs: {with_rf} of "
                    f"{len(seedwise)} contain random forest, and the main "
                    f"text must say so in those words")

    N += 1
    # the compression figures carry four decimals wherever they appear
    comp = pd.read_csv(os.path.join(RES, "public_dti_summary.csv"))
    comp = comp.set_index(["dataset", "model"])
    pg = (comp.loc[("bindingdb", "DrugBAN"), "auc_pooled"]
          - comp.loc[("bindingdb", "TargetPrior"), "auc_pooled"])
    wg = (comp.loc[("bindingdb", "DrugBAN"), "auc_within"]
          - comp.loc[("bindingdb", "TargetPrior"), "auc_within"])
    # three decimals round the pooled gap to 0.061 and lose the 6.6 ratio,
    # so the BindingDB compression is quoted at four wherever it appears
    quoted = re.findall(r"prior to the deep model is ([\d.]+) while the "
                        r"within-target term spans ([\d.]+)", MAIN)
    quoted += re.findall(r"inputs to a published deep model is ([\d.]+),", SI)
    if not (f"{pg:.4f}" == "0.0615" and f"{wg:.4f}" == "0.4030"
            and quoted and all(v in ("0.0615", "0.4030")
                               for q in quoted for v in
                               (q if isinstance(q, tuple) else (q,)))):
        FAIL.append("BindingDB compression must be quoted as 0.0615 and "
                    f"0.4030 everywhere (recomputed {pg:.4f}, {wg:.4f}; "
                    f"found {quoted})")

    N += 1
    # Figure 4 and Supplementary Table S37 must bin the same resamples
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ncf", "/home/claude/m2or-provenance/nc_figures.py")
    src = open("/home/claude/m2or-provenance/nc_figures.py").read()
    m = re.search(r"STRESS_EDGES = \[([^\]]*)\]", src)
    edges = [float(x) for x in m.group(1).split(",")] if m else []
    want = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75]
    si_bins = re.findall(r"\$\[([\d.]+), ([\d.]+)[)\]]\$\s*&", SI)
    lefts = sorted({float(a) for a, _ in si_bins})
    if not (edges[:9] == want and lefts == want and "right=False" in src):
        FAIL.append("Figure 4 must use the half-open bins of Table S37 "
                    f"(figure {edges[:9]}, table {lefts})")

if pd is not None and os.path.isdir(RES):
    # ---------------------------------------------- claims against the tables
    # Three rounds running, a corrected sentence was left standing beside the
    # sentence it replaced. These checks recompute the ordering from the
    # released per-seed table and read the claim out of the documents, so a
    # survivor fails rather than waiting for a reader to find it.
    sw = pd.read_csv(os.path.join(RES, "public_dti_seed_sweep.csv"))
    sw = sw[sw.split == "random"]
    MEASURES = {"hits_at_budget": "actives per ten assays",
                "precision_at_5": "precision@5",
                "ef_5": "enrichment at 5 per cent"}
    NICE = {"TargetPrior": "the prior", "MorganLogistic": "logistic",
            "MorganRandomForest": "random forest",
            "MorganHistGB": "boosting"}

    def order(ds, col):
        g = sw[sw.dataset == ds].groupby("model")[col].mean()
        return list(g.sort_values(ascending=False).index)

    N += 1
    # random forest's rank on BindingDB under each measure, as the SI states it
    ranks = {}
    for col in MEASURES:
        o = order("bindingdb", col)
        ranks[col] = o.index("MorganRandomForest") + 2   # DrugBAN sits above
    pooled_rank = order("bindingdb", "auc_pooled").index("MorganRandomForest") + 2
    want = ("last by pooled AUROC, third by actives recovered and by\n"
            "precision@5, and second by mean enrichment at 5 per cent")
    if not (pooled_rank == 5 and ranks["hits_at_budget"] == 3
            and ranks["precision_at_5"] == 3 and ranks["ef_5"] == 2
            and want in SI):
        FAIL.append("random forest on BindingDB ranks %d pooled and %d/%d/%d "
                    "on the three screening measures; the SI sentence must "
                    "say exactly that"
                    % (pooled_rank, ranks["hits_at_budget"],
                       ranks["precision_at_5"], ranks["ef_5"]))

    N += 1
    # the three screening measures do not agree on BindingDB, and the SI must
    # not claim they do
    orders = {c: order("bindingdb", c) for c in MEASURES}
    agree = len({tuple(v) for v in orders.values()}) == 1
    if agree:
        FAIL.append("the three screening orderings now agree on BindingDB; "
                    "the SI paragraph that names the disagreement is stale")

    N += 1
    # Human's figure bars and its Supplementary row are the same five-seed mean
    hm = sw[(sw.dataset == "human")
            & (sw.model == "MorganRandomForest")].auc_pooled
    if not (f"{hm.mean():.4f}" == "0.9612"
            and f"${hm.mean():.4f}\\pm{hm.std(ddof=1):.4f}$" in SI
            and "five-seed means like every other bar here" in MAIN):
        FAIL.append("Human's random forest must be the five-seed mean "
                    f"{hm.mean():.4f} in both the table and the caption")

both("the four force-only checkpoints are pointed at, not dropped",
     "the four trained on forces alone all invert too",
     "Of the 24 published checkpoints, 20 were trained with an energy term")

if pd is not None and os.path.isdir(RES):
    N += 1
    # Figure 3e's estimator must be the one Methods defines: the percentage is
    # formed inside each repeat, not by dividing the mean paired difference by
    # the grand pooled mean. The two agree on the headline and differ on the
    # interval, and the manuscript carried one of each for three versions.
    ns = pd.read_csv(os.path.join(RES, "nested_selection_M2OR_T1.csv"))
    g = ns.groupby("repeat")
    w, p = g.within_hits_at_budget.mean(), g.pooled_hits_at_budget.mean()
    per_repeat = float((100 * (w / p - 1)).mean())
    ratio_of_means = float(100 * (w.mean() / p.mean() - 1))
    src = open("/home/claude/m2or-provenance/nc_figures.py").read()
    if not (round(per_repeat) == 9
            and "def repeat_ratio(col):" in src
            and "gain = repeat_ratio(\"hits_at_budget\").mean()" in src
            and "the point estimate is the mean of those five ratios" in MAINF
            .replace("\n", " ")):
        FAIL.append("the +9%% claim must be the mean of the five per-repeat "
                    "ratios (%.2f%%), as Methods defines it, not the ratio of "
                    "the two overall means (%.2f%%)"
                    % (per_repeat, ratio_of_means))

if pd is not None and os.path.isdir(RES):
    N += 1
    # Figure 1f: the two weights are alike at four decimals, not equal
    pdd = pd.read_csv(os.path.join(RES, "public_dti_decomposition.csv"))
    pdd = pdd[pdd.split == "random"].set_index(["dataset", "model"])
    wb = float(pdd.loc[("biosnap", "TargetPrior"), "w"])
    wh = float(pdd.loc[("human", "TargetPrior"), "w"])
    gap = abs(float(pdd.loc[("human", "TargetPrior"), "auc_pooled"])
              - float(pdd.loc[("biosnap", "TargetPrior"), "auc_pooled"]))
    src = open("/home/claude/m2or-provenance/nc_figures.py").read()
    if not (wb != wh and f"{wb:.4f}" == f"{wh:.4f}"
            and "similar $w$" in src and f"{gap:.3f}" == "0.088"
            and flat("0.00044 and 0.00036") in MAINF
            and flat(f"differ by {gap:.3f} in pooled AUROC") in MAINF):
        FAIL.append("Figure 1f must call the two weights similar, not the "
                    f"same: {wb:.5f} against {wh:.5f}, priors {gap:.4f} apart")

    N += 1
    # Table S8's random rows are five-seed means, and its caption must say so
    sw = pd.read_csv(os.path.join(RES, "public_dti_seed_sweep.csv"))
    sw = sw[(sw.split == "random") & (sw.dataset == "bindingdb")
            & (sw.model == "MorganHistGB")]
    one = float(pdd.loc[("bindingdb", "MorganHistGB"), "ef_5"])
    many = float(sw.ef_5.mean())
    if not (f"{many:.2f}" == "2.49" and f"{one:.2f}" == "2.91"
            and "2.49 here against 2.91 for seed 0 alone" in SIF
            .replace("  ", " ")):
        FAIL.append("Table S8's caption must say its random rows are five-seed "
                    f"means ({many:.2f}) and not one seed ({one:.2f})")

    N += 1
    # Matbench: tau is over the 67 models, the pair count over 68 predictors
    mm = pd.read_csv(os.path.join(RES, "materials_summary.csv"))
    mods = mm[mm.kind == "model"]
    from scipy.stats import kendalltau
    t67 = kendalltau(mods.pooled, mods.within).statistic
    t68 = kendalltau(mm.pooled, mm.within).statistic
    import math
    if not (len(mods) == 67 and len(mm) == 68
            and f"{t67:.3f}" == "0.941" and f"{t68:.3f}" == "0.943"
            and math.comb(len(mm), 2) == 2278
            and "excludes the prior" in SIF):
        FAIL.append("Matbench: tau is over %d models (%.3f) while the 2278 "
                    "pairs are over %d predictors; the SI must say which is "
                    "which" % (len(mods), t67, len(mm)))

if pd is not None and os.path.isdir(RES):
    N += 1
    # Ties are not inversions. The released pair table must carry the tie
    # share, the code must use the tolerance rule, and the pair-level counts
    # the SI reports must be the same under either rule -- which is what makes
    # the correction safe to describe as changing no reported number.
    bs = open("/home/claude/m2or-provenance/"
              "public_dti_bootstrap_analysis.py").read()
    bp = pd.read_csv(os.path.join(RES, "public_dti_bootstrap_pairs.csv"))
    rule = pd.read_csv(os.path.join(RES, "public_dti_rule.csv"))
    inv = rule[rule.observed].set_index(["dataset", "model_a", "model_b"])
    rep = bp.groupby(["dataset", "model_a", "model_b"]).frac_inverted.max()
    r = rep.reindex(inv.index)
    nf = rep.reindex(inv[~inv.has_forest].index)
    if not ("def inverted(d_screen, d_pooled):" in bs
            and "inv = (d > 0) != (dpo > 0)" not in bs
            and "frac_tied" in bp.columns
            and len(inv) == 27 and int(rule.agree.sum()) == 68
            and int((r >= 0.95).sum()) == 18 and int((r >= 0.50).sum()) == 27
            and len(nf) == 19 and int((nf >= 0.95).sum()) == 12
            and flat("Ties are not inversions") in SIF):
        FAIL.append("the bootstrap must exclude ties and the SI must say so; "
                    f"{len(inv)} inverting pairs, {int((r >= 0.95).sum())} at "
                    f"95 per cent, {int(rule.agree.sum())} of 72 agreeing")

    N += 1
    # the three statistics of one quantity, each named where it is used
    swx = pd.read_csv(os.path.join(RES, "public_dti_seed_sweep.csv"))
    swx = swx[(swx.split == "random") & (swx.dataset == "bindingdb")
              & (swx.model == "MorganHistGB")]
    bsx = pd.read_csv(os.path.join(RES, "public_dti_bootstrap.csv"))
    bsx = bsx[(bsx.dataset == "bindingdb") & (bsx.model == "MorganHistGB")]
    dcx = pd.read_csv(os.path.join(RES, "public_dti_decomposition.csv"))
    one = float(dcx[(dcx.dataset == "bindingdb") & (dcx.split == "random")
                    & (dcx.model == "MorganHistGB")].ef_5.iloc[0])
    boot, five = float(bsx.ef_5.mean()), float(swx.ef_5.mean())
    want = flat(f"EF@5\\% is {one:.3f} on the released")
    if not (f"{one:.3f}" == "2.913" and f"{boot:.3f}" == "2.922"
            and f"{five:.3f}" == "2.491" and want in SIF
            and flat(f"they are {one:.3f}, {boot:.3f} and {five:.3f}") in SIF):
        FAIL.append("the SI must name all three statistics of the BindingDB "
                    f"booster's EF@5%%: {one:.3f} on the test set, {boot:.3f} "
                    f"as a replicate mean, {five:.3f} over five seeds")

if pd is not None and os.path.isdir(RES):
    N += 1
    # the abstract's score-offset range, recomputed from the released table
    so = pd.read_csv(os.path.join(RES, "score_offset_M2OR_T1.csv"))
    so = so[so.model == "HistGB"]
    lo, hi = float(so.auc_worst.mean()), float(so.auc_best.mean())
    if not (f"{lo:.3f}" == "0.098" and f"{hi:.3f}" == "0.903"
            and flat(f"moves pooled AUROC from {lo:.3f} to {hi:.3f}") in MAINF):
        FAIL.append(f"the abstract must carry the offset range {lo:.3f} to "
                    f"{hi:.3f} with the within-target rankings held fixed")

nowhere("the superseded single-seed claim for Table S8",
        r"a single run on a single released split", "si")
nowhere("AdsorbML described by one protocol only",
        r"instead runs a DFT single point on the ML-relaxed structure")

# the title, identical in all three documents
TITLE = "Composition-dependent decoupling of pooled AUROC from scientific screening utility"
N += 1
COVER = open(os.path.join(MS, "cover.tex")).read()
if not all(flat(TITLE) in flat(t) for t in (MAIN, SI, COVER)):
    missing = [n for n, t in (("manuscript", MAIN), ("SI", SI), ("cover", COVER))
               if flat(TITLE) not in flat(t)]
    FAIL.append(f"the title must read {TITLE!r} in all three documents; "
                f"missing from {', '.join(missing)}")
nowhere("the superseded sentence-form title",
        r"Test-set composition can decouple")

# absolutes that were each true of an earlier draft and false of this one
nowhere("superseded absolutes about the inverting pairs",
        r"(Every seed-consistent inversion|in every inverting pair|"
        r"Every inverting pair)")
nowhere("superseded absolutes about the screening columns",
        r"(third on every screening column|"
        r"every one of the three screening measures)")
nowhere("the pooled weight claimed for every OC20 setting",
        r"\$w = 0\.0010\$ throughout", "main")

# ---------------------------------------------------- this round's new guards
# The figure script has to run: every entry of its job table must name a
# function that exists, and each figure's panel letters must be consecutive
# from "a" or from "b" (the schematic panels are placed separately).
N += 1
try:
    SRC = open("/home/claude/m2or-provenance/nc_figures.py").read()
    import ast
    tree = ast.parse(SRC)
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    called = set(re.findall(r'"\w": \((fig\w+), "', SRC))
    missing = sorted(called - defined)
    if missing:
        FAIL.append("nc_figures.py's job table names undefined %s"
                    % ", ".join(missing))
    bad = []
    pos = {f: SRC.index("def %s(" % f) for f in defined if f.startswith("fig")}
    order = sorted(pos, key=pos.get)
    for k, fn in enumerate(order):
        end = pos[order[k + 1]] if k + 1 < len(order) else len(SRC)
        L = re.findall(r'letter\((?:ax\[\d\]|[A-Z]), "(\w)"\)',
                       SRC[pos[fn]:end])
        if L and (sorted(L) != L or len(set(L)) != len(L)
                  or any(ord(c) - ord(L[0]) != i for i, c in enumerate(L))):
            bad.append("%s %s" % (fn, "".join(L)))
    if bad:
        FAIL.append("panel letters are not consecutive in " + "; ".join(bad))
except OSError:
    pass

# The ChEMBL T3 verdict: both populations reported, neither asserted as the
# outcome, and the retired one-line verdict gone.
N += 1
for frag in ("report T3 as undetermined on ChEMBL",
             "the ordering claim as holding for M2OR alone",
             "on the pre-specified population every"):
    if frag not in SIF:
        FAIL.append("the SI must report the ChEMBL T3 comparison as "
                    "undetermined on both populations (missing %r)" % frag)
        break
nowhere("the retired ChEMBL T3 verdict",
        r"because no learner beats the prior on T3", "si")
nowhere("a claim that the 5-fold non-result shows the prior competing",
        r"The replication task is thus the one task on which the", "si")
N += 1
if "the smallest two-sided exact $p$ the test can return is 0.0625" not in SIF:
    FAIL.append("the SI must state the power limit of the five T3 folds")

# w = 1/K is sufficient, not necessary
nowhere("the retired necessary-condition claim about 1/K",
        r"(holds only when that spread|Uniformity is what the approximation needs)")
N += 1
if "sufficient and neither class's uniformity is necessary" not in SIF:
    FAIL.append("the SI must state that uniformity of one class suffices")

# Table S39's random-forest difference rounds to +0.014
N += 1
if "$+0.015$ (2/5" in SIF:
    FAIL.append("Table S39 rounds the random-forest difference wrongly: "
                "the raw value is +0.014468")

# ------------------------------------------------- this round's label guards
# The Methods description of which labels train and which score must match
# run_benchmark.py, which is the only place that decides it.
N += 1
try:
    RB = open("/home/claude/m2or-provenance/run_benchmark.py").read()
    consensus_on_T1_only = "evaluate(R, X, F[t], t, t == 'T1', a.out)" in RB
    scored_on_observed = "roc_auc_score(y[te], p)" in RB
    tie_to_negative = "> 0.5).astype(int)" in RB
    if not (consensus_on_T1_only and scored_on_observed and tie_to_negative):
        FAIL.append("run_benchmark.py no longer matches the Methods account of "
                    "labels (consensus on T1 only, scoring on observed held-out "
                    "calls, ties negative)")
    for frag in ("the training label\nis a pair-level majority",
                 "scored against\nthe observed calls of the held-out records"):
        if flat(frag) not in MAINF:
            FAIL.append("Methods must state the label rule the harness "
                        "implements (missing %r)" % frag)
            break
except OSError:
    pass
nowhere("the retired claim that T1 and T2 are scored on the training consensus",
        r"on T1 and T2 it\s+is that training-side consensus", "main")

# The eligibility threshold the specification names against the one in the code
if pd is not None and os.path.isdir(RES):
    N += 1
    t3 = pd.read_csv(os.path.join(RES, "chembl_decomp",
                                  "within_receptor_all.csv"))
    t3 = t3[t3.task == "T3"]
    nt = t3.groupby("fold").n_test.first()
    piv = t3.pivot(index="fold", columns="model", values="auc_pooled")
    keep = nt[nt >= 40].index
    want = {"ReceptorPrior": 0.576, "Logistic": 0.667,
            "RandomForest": 0.857, "HistGB": 0.803}
    got = piv.loc[keep].mean()
    if len(keep) != 22 or any(abs(got[k] - v) > 0.0005 for k, v in want.items()):
        FAIL.append("the SI's 40-record recomputation no longer matches the "
                    "released table (%d folds, %s)"
                    % (len(keep), got.round(3).to_dict()))
    for frag in ("the test-fold threshold is 30 where the specification says 40",
                 "0.667, 0.857 and 0.803"):
        if frag not in SIF:
            FAIL.append("the SI must report the eligibility-threshold "
                        "difference (missing %r)" % frag)
            break

# Table S35 must state which fold count each column rests on
N += 1
if "the pooled\ncolumn averages 27 folds" not in SI and \
   "the pooled column averages 27 folds" not in SIF:
    FAIL.append("Table S35's caption must give the per-column fold counts")

# the 1/K counterexample must be exact
N += 1
if "(3, 10, 2)/15" not in SIF:
    FAIL.append("the 1/K counterexample must be the exact one, q = (3,10,2)/15")

# ---------------------------------------------- this round's typography and
# analysis guards
# Paragraphs must be indented: \captionof outside a float leaks \parindent = 0.
N += 1
_n_cap = SI.count("\\captionof{table}")
_n_wrapped = SI.count("{\\captionof{table}")
if _n_cap != _n_wrapped:
    FAIL.append("%d of %d uses of \\captionof are not wrapped in braces, so "
                "each leaves \\parindent = 0pt behind and every paragraph "
                "after it sets flush left"
                % (_n_cap - _n_wrapped, _n_cap))

# Every tabular row must match its column spec.
N += 1
_bad = []
for _f, _src in (("main5.tex", MAIN), ("si4.tex", SI)):
    for _m in re.finditer(
            r"\\begin\{(tabular|longtable)\}(\[[^\]]*\])?\{([^}]*)\}(.*?)\\end\{\1\}",
            _src, re.S):
        _n = len(re.findall(r"[lcrp]", re.sub(r"p\{[^}]*\}", "p", _m.group(3))))
        for _row in _m.group(4).split("\\\\"):
            _row = re.sub(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{[^{}]*\}",
                          lambda q: "&" * (int(q.group(1)) - 1), _row)
            _row = re.sub(r"\\(mid|top|bottom)rule|\\cmidrule(\([^)]*\))?\{[^}]*\}",
                          "", _row).strip()
            if _row and not _row.startswith("%"):
                _c = _row.count("&") + 1
                if _c > 1 and _c != _n:
                    _bad.append("%s line %d: %d columns declared, %d cells"
                                % (_f, _src[:_m.start()].count("\n") + 1, _n, _c))
if _bad:
    FAIL.append("; ".join(sorted(set(_bad))[:3]))

# The heterogeneous-noise result, recomputed from its released table.
if pd is not None and os.path.isdir(RES):
    N += 1
    _p = os.path.join(RES, "chembl_label_noise_heterogeneous.csv")
    if not os.path.exists(_p):
        FAIL.append("the heterogeneous label-noise table is missing")
    else:
        _h = pd.read_csv(_p)
        if int(_h.inverted.sum()) or int(_h.screen_inverted.sum()) \
           or int(_h.draws.sum()) != 1200 or bool((_h.gap >= 0).any()):
            FAIL.append("the heterogeneous noise run no longer shows zero "
                        "inversions in 1200 draws (%d pooled, %d screening, "
                        "%d draws)" % (_h.inverted.sum(), _h.screen_inverted.sum(),
                                       _h.draws.sum()))
        elif "never appeared in 1200 draws" not in MAINF:
            FAIL.append("the Discussion must report the heterogeneous-noise "
                        "result, not call uneven noise untested")
nowhere("the retired claim that uneven noise is untested",
        r"Uneven noise is untested", "main")

# The bootstrap grouping effect, recomputed from its released table.
if pd is not None and os.path.isdir(RES):
    N += 1
    _p = os.path.join(RES, "bootstrap_grouping_effect.csv")
    if not os.path.exists(_p):
        FAIL.append("the bootstrap grouping table is missing")
    else:
        _g = pd.read_csv(_p).groupby("dataset").mean(numeric_only=True)
        _ok = (abs(_g.loc["bindingdb", "w_copy"] - 0.001808) < 5e-6
               and abs(_g.loc["bindingdb", "w_identity"] - 0.003581) < 5e-6
               and abs(_g.loc["biosnap", "w_copy"] - 0.000444) < 5e-6
               and abs(_g.loc["biosnap", "w_identity"] - 0.000888) < 5e-6)
        if not _ok:
            FAIL.append("the bootstrap grouping effect no longer matches the "
                        "SI: %s" % _g[["w_copy", "w_identity"]].round(6).to_dict())
        elif "it reproduces the quantity the benchmark actually has" not in SIF:
            FAIL.append("the SI must report the grouping effect it says it "
                        "measured")
nowhere("the retired refusal to size the grouping effect",
        r"we state that rather than estimate its size", "si")

# --------------------------------------------------------- the cover letter
# Every figure the cover letter quotes must be one the manuscript states.
try:
    COVER = open(os.path.join(MS, "cover.tex")).read()
    COVERF = flat(COVER)
except OSError:
    COVER = COVERF = ""
if COVERF:
    for _claim, _frag in [
            ("the offset range", "0.098 to 0.903"),
            ("the OC20 within-system gains", "0.33 and\n0.36"),
            ("the OC20 pooled gain", "pooled AUROC by only 0.05"),
            ("the energy-trained count", "all 20 energy-trained public\ncheckpoints"),
            ("the DrugBAN weights", "0.0018, 0.0004 and 0.0004"),
            ("the prior's three values", "0.900, 0.806 and 0.894"),
            ("the inverting pairs", "27 invert between the two orderings and 19"),
            ("the Matbench model count", "orderings of 67 models agree"),
            ("M2OR's weight", "0.0033"),
            ("the certified receptors", "33 receptors our audit certifies"),
            ("the two noise runs", "1000 draws of uniform noise and\n1200")]:
        N += 1
        if flat(_frag) not in COVERF:
            FAIL.append("the cover letter no longer states %s (%r)"
                        % (_claim, _frag))
    # and the figures it shares with the manuscript must agree there too
    for _claim, _frag in [("the offset range", "0.098 to\n0.903"),
                          ("M2OR's weight", "$w = 0.0033$")]:
        N += 1
        if flat(_frag) not in MAINF:
            FAIL.append("the manuscript no longer states %s, which the cover "
                        "letter quotes" % _claim)
    N += 1
    if "Uneven noise is untested" in COVERF or "Heterogeneous noise remains untested" in COVERF:
        FAIL.append("the cover letter still calls heterogeneous noise untested")

# the known notices on cited work, carried forward from earlier rounds
KNOWN_NOTICES = {"riebesell2025matbench": "Author Correction, checked"}
for key in KNOWN_NOTICES:
    N += 1
    if key not in MAIN and key not in SI:
        FAIL.append(f"citation {key} has vanished from both files")

if FAIL:
    print(f"{len(FAIL)} of {N} CROSS-CHECKS FAILED")
    for f in FAIL:
        print("  -", f)
    sys.exit(1)
print(f"CROSS-CHECK PASSED ({N} shared quantities)")
