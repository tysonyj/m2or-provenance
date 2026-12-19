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
