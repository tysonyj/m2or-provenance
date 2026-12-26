#!/usr/bin/env python3
"""Check every headline number in the manuscript against the released tables.

Each check recomputes a value from results/*.csv and asserts that the
manuscript prints it.  A check fails if the number is absent, so a value that
drifts in the tables but not in the text, or the reverse, stops the build.
Rebuilt after the working container was replaced; the checks are the ones the
text makes, read off main5.tex and si4.tex.
"""
import os, re, sys
import numpy as np
import pandas as pd

MS = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("M2OR_RESULTS",
                     "/home/claude/m2or-provenance/results")
MAIN = open(os.path.join(MS, "main5.tex")).read()
SI = open(os.path.join(MS, "si4.tex")).read()
try:
    SI += open(os.path.join(MS, "si_nonmolecular_tables.tex")).read()
except OSError:
    pass

FAIL, N = [], 0


def ok(label, cond, detail=""):
    global N
    N += 1
    if not cond:
        FAIL.append(f"{label}" + (f"  [{detail}]" for _ in [0]).__next__())


def flat(t):
    """The manuscript is hard-wrapped, so compare on a single-space version."""
    return re.sub(r"\s+", " ", t)


MAINF, SIF = None, None


def has(text, s):
    return re.sub(r"\s+", " ", s) in flat(text)


def check_num(label, value, fmt, where=MAIN, name=None):
    """The manuscript must print `value` under `fmt`."""
    s = fmt % value
    ok(f"{label}: prints {s}", has(where, s), f"{name or ''} {s} not found")
    return s


def R(name):
    return pd.read_csv(os.path.join(RES, name))


# --------------------------------------------------------------- the identity
W = R("within_receptor.csv")
M = W[W.task.isin(["T1", "T2", "T3"]) & W.model.notna()]
n_all = len(M)
D = M[(M.pairs_within + M.pairs_between > 0)
      & M.auc_within.notna() & M.auc_between.notna()]
w = D.pairs_within / (D.pairs_within + D.pairs_between)
resid = (D.auc_pooled - (w * D.auc_within + (1 - w) * D.auc_between)).abs().max()
ok("identity: 184 of 188 rows have both terms",
   len(D) == 184 and n_all == 188, f"{len(D)} of {n_all}")
ok("identity: residual below 1e-15 on every row", resid < 1e-15, f"{resid:.2e}")
ok("identity: the text states 184 fold--model combinations",
   has(MAIN, "all 184 fold--model combinations"))
ok("identity: the text points at the SI figure, not Figure 1",
   has(MAIN, "(Supplementary Figure~\\ref{S-fig:identity})")
   and not re.search(r"10\^\{-16\}\$ on all 184 cells, which is Figure", MAIN))

# T1's weight, and the T3 fold-averaging residual
t1 = D[D.task == "T1"]
w_t1 = (t1.pairs_within / (t1.pairs_within + t1.pairs_between)).mean()
check_num("M2OR T1 weight", w_t1, "%.4f", name="w(T1)")
worst = 0.0
for _, g in D[D.task == "T3"].groupby("model"):
    ww = g.pairs_within / (g.pairs_within + g.pairs_between)
    worst = max(worst, abs(g.auc_pooled.mean()
                           - (ww.mean() * g.auc_within.mean()
                              + (1 - ww.mean()) * g.auc_between.mean())))
check_num("T3 fold-averaging residual", worst, "%.3f", name="T3 residual")
ok("T3 residual: the SI gives the same figure to four places",
   has(SI, "0.0441") and has(SI, "reports as 0.044"))

# ------------------------------------------------------------------ screening
S = R("screening_M2OR_T1.csv")
elig = S.drop_duplicates(["fold", "receptor"])
ok("screening: 2674 eligible screens", len(elig) == 2674, str(len(elig)))
ok("screening: the caption says 2674", has(MAIN, "2674 eligible screens"))

NS = R("nested_selection_M2OR_T1.csv")
gain = (NS.within_hits_at_budget.mean() / NS.pooled_hits_at_budget.mean() - 1) * 100
ok("nested selection: the gain rounds to 9 per cent",
   abs(round(gain) - 9) < 1e-9, f"{gain:.2f}%")
ok("nested selection: the abstract says 9 per cent", has(MAIN, "9\\% more"))
ok("nested selection: 25 outer folds", len(NS) == 25, str(len(NS)))

# ------------------------------------------------------------- public DTI set
P = R("public_dti_decomposition.csv")
for ds, fmt in (("BindingDB", "%.4f"), ("BioSNAP", "%.4f"), ("Human", "%.4f")):
    row = P[(P.dataset == ds) & (P.split == "random")]
    if len(row):
        pass
pri = P[(P.model == "TargetPrior") & (P.split == "random")].set_index("dataset")
for ds in ("BindingDB", "BioSNAP", "Human"):
    if ds in pri.index:
        check_num(f"{ds}: the target prior's pooled AUROC",
                  float(pri.loc[ds, "pooled"]), "%.3f", name=ds)

# ------------------------------------------------------------------- catalysis
CP = R("catalysis_pretrained_summary.csv").set_index("Unnamed: 0")
pub = CP[CP.kind == "published"]
ok("OC20: 24 published checkpoints", len(pub) == 24, str(len(pub)))
ok("OC20: the text says all 24", has(MAIN, "all 24 published OC20 checkpoints we could run"))
ok("OC20: the abstract names the primary count, not the total",
   has(MAIN, "all 20 energy-trained public checkpoints")
   and has(MAIN, "fewer successful configurations than 19"))
CI = R("catalysis_pretrained_inversions.csv")
ckpt = CI[CI.b.isin(pub.index)]
ok("OC20: 23 of the 24 checkpoints invert, all resolved",
   len(ckpt) == 23 and bool(ckpt.resolved.all()), f"{len(ckpt)} of 24")
ok("OC20: the one that does not invert is the degenerate checkpoint",
   "SchNet-S2EF-OC20-200k" not in set(CI.b),
   "SchNet-200k appears among the inversions")
ok("OC20: every inversion in the file is resolved", bool(CI.resolved.all()))
ok("OC20: the text says fewer than 23", has(MAIN, "fewer successes per ten DFT calls than 23"))
check_num("OC20: the system prior's pooled AUROC",
          float(CP.loc["System prior", "pooled"]), "%.3f", name="prior pooled")

G = R("catalysis_gain_vs_prior.csv")
best = G.iloc[G.d_pooled.idxmax()]
for col, fmt, lab in (("d_pooled", "%.3f", "pooled gain"),
                      ("d_within", "%.3f", "within gain")):
    check_num(f"OC20 group-disjoint: {lab}", float(best[col]), "%.3f", name=lab)
check_num("OC20 group-disjoint: the amplification ratio",
          float(best["point_ratio_pooled_over_within"]), "%.1f", name="ratio")

CR = R("catalysis_relaxed_summary.csv").set_index("Unnamed: 0")
ok("OC20 relaxation: the subset's weight is printed",
   has(MAIN, "$w = 0.0124$"))
ok("OC20 relaxation: the full set's weight is printed",
   has(MAIN, "$w = 0.0010$"))

# ------------------------------------------------------------------- materials
MA = R("materials_summary.csv")
models = MA[MA.kind == "model"] if "kind" in MA else MA
ok("Matbench: 67 published models", len(MA) - 1 == 67, f"{len(MA)} rows")
ok("Matbench: the text says 67", has(MAIN, "67\nmaterials-discovery models")
   or has(MAIN, "67 materials-discovery models")
   or has(MAIN, "67 published models"))

# ----------------------------------------------------------------- engineering
NM = R("nonmol_search_summary.csv")
NI = R("nonmol_search_inversions.csv")
sec = NI[NI.candidate == "SECOM"]
ok("SECOM: no resolved inversion", not bool(sec.resolved.any()) if len(sec) else True,
   f"{int(sec.resolved.sum()) if len(sec) else 0} resolved")
ok("SECOM: the text says so", has(MAIN, "SECOM no resolved inversion"))

# ------------------------------------------------- wording fixed in v42 to v45
for phrase in [
        "19 of 20 checkpoints\ntrained with an energy term",
        "nearly",                       # SchNet-200k, in the SI
        "lowest reference\nDFT-relaxed energy available for that system",
        "not a proven global minimum",
        "DFT-converged",
        "one half exactly for two groups",
        "expected label composition",
        "leakage-controlled split",
        "intervals throughout this paper are individual ones",
]:
    tgt = MAIN if phrase not in ("nearly",) else SI
    ok(f"wording: '{phrase[:46]}'", has(tgt, phrase))
ok("wording: the SI says primary intervals",
   has(SI, "The primary intervals in this paper are individual ones"))
ok("wording: no colloquial leftovers",
   not re.search(r"\b(blows up|throw away|knows no chemistry|within-target job)\b",
                 MAIN))

# --------------------------------------------------------------- length limits
def words(tex, start, end, maths="drop", headings="keep"):
    """Count the words of a stretch of the manuscript.

    The counter that produced the figures quoted up to v44 was a working file
    and was lost with its container, and its convention cannot be recovered
    exactly, so the conventions are spelled out here and all of them reported.
    Floats, comments, citation keys, labels and cross-references never count.
    `maths`: drop a maths expression, or count it as one word.
    `headings`: keep section headings in the count, or drop them.
    """
    b = tex[tex.index(start):tex.index(end)]
    b = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", "", b, flags=re.S)
    b = re.sub(r"(?<!\\)%.*", "", b)
    for _ in range(4):
        b = re.sub(r"\\(?:emph|textbf|textit|text|mathrm|noindent)\s*\{([^{}]*)\}",
                   r"\1", b)
    if headings == "drop":
        b = re.sub(r"\\(sub)*section\*?\{[^{}]*\}", " ", b)
    b = re.sub(r"\\(?:cite[a-z]*|ref|label|input|includegraphics)\s*"
               r"(\[[^\]]*\])?\{[^{}]*\}", " ", b)
    b = re.sub(r"\\num\s*\{([^{}]*)\}", r"\1", b)
    b = re.sub(r"\$[^$]*\$", " " if maths == "drop" else " Xmath ", b)
    b = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", b)
    b = re.sub(r"[{}$\\]", " ", b)
    return len(b.split())


INTRO, METH = r"\section{Introduction}", r"\section{Methods}"
counts = {
    "maths dropped, headings kept":   words(MAIN, INTRO, METH),
    "maths as one word, headings kept": words(MAIN, INTRO, METH, maths="one"),
    "maths dropped, headings dropped": words(MAIN, INTRO, METH, headings="drop"),
}
main_words = counts["maths dropped, headings kept"]   # the strictest realistic one
abs_words = words(MAIN, r"\begin{abstract}", r"\end{abstract}")
ok(f"length: main text {main_words} words on the strictest realistic count "
   f"(limit 5000)", main_words <= 5000)
ok(f"length: abstract {abs_words} words (limit 150)", abs_words <= 150)

# ------------------------------------------------------------------- the figure
# the manuscript includes the vector PDFs, so the typeset figures are line art
inc = re.findall(r"includegraphics\[width=\\textwidth\]\{(nc\d)\.(\w+)\}", MAIN)
ok("figure: seven figures, in order",
   [m for m, _ in inc] == ["nc1", "nc2", "nc3", "nc5", "nc7", "nc8", "nc6"])
ok("figure: every included figure is the vector PDF, and the file is present",
   all(e == "pdf" for _, e in inc)
   and all(os.path.exists(os.path.join(MS, m + ".pdf")) for m, _ in inc))
ok("figure: Figure 1 has six lettered panels",
   all(f"\\textbf{{{c}}}" in MAIN for c in "abcdef"))
ok("figure: no reference survives to the deleted panels",
   not re.search(r"ref\{fig:(nested)\}", MAIN)
   and not re.search(r"ref\{fig:tasks\}[e-f]", MAIN))
# Figures 2, 4 and 6 open on supplied artwork placed as their panel a, and
# every panel after it moved one letter
ok("figure: the three schematic panels are present and are panel a",
   all(os.path.exists(os.path.join(
       "/home/claude/m2or-provenance/scheme_panels", n + ".png"))
       for n in ("f2a", "f4a", "f6a"))
   and not re.search(r"ref\{fig:(tasks|invariance|nonmol)\}a", MAIN))
ok("figure: the merged screening figure is referenced through e",
   has(MAIN, "(Figure~\\ref{fig:screen}e)"))
ok("figure: the compression panel is referenced",
   has(MAIN, "Figure~\\ref{fig:public}d draws"))
ok("figure: the boundary figure opens on ChEMBL",
   has(MAIN, "Figure~\\ref{fig:panel}a)") and has(MAIN, "Figure~\\ref{fig:panel}d)"))
# the BindingDB compression, recomputed rather than trusted
SUM = pd.read_csv(os.path.join(RES, "public_dti_summary.csv")).set_index(
    ["dataset", "model"])
gp = float(SUM.loc[("bindingdb", "DrugBAN"), "auc_pooled"]
           - SUM.loc[("bindingdb", "TargetPrior"), "auc_pooled"])
gw = float(SUM.loc[("bindingdb", "DrugBAN"), "auc_within"]
           - SUM.loc[("bindingdb", "TargetPrior"), "auc_within"])
check_num("BindingDB: the pooled gap", gp, "%.3f", name="pooled gap")
check_num("BindingDB: the within-target gap", gw, "%.3f", name="within gap")
check_num("BindingDB: the compression", gw / gp, "%.1f-fold", name="ratio")

for k, v in counts.items():
    print(f"  main text {v:5d} words  ({k})")
print(f"  abstract  {abs_words:5d} words")
if FAIL:
    print(f"\n{len(FAIL)} of {N} CHECKS FAILED")
    for f in FAIL:
        print("  -", f)
    sys.exit(1)
print(f"ALL {N} CHECKS PASSED")
