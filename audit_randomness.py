#!/usr/bin/env python3
"""A reliability audit of every random number the paper's results depend on,
and of the released tables themselves.

Sections
  1  Static scan: every RNG constructed in the repository's analysis scripts,
     and whether it is seeded.
  2  Released tables: duplicates, missing values, counts, and the two
     structural identities (a group-constant score scores 0.500 within a group;
     pooled = w*within + (1-w)*between).
  3  Determinism: the analyses that can be rerun here are rerun and compared
     with the released tables, bit for bit where the arithmetic allows.
  4  The tie-break: how much of the reported numbers depends on the random
     tie-break, and what happens when its stream is varied.
  5  The bootstrap: that paired comparisons share resamples (common random
     numbers), and what the intervals do under other seeds.

Usage: python3 audit_randomness.py --out results [--quick]
"""
import argparse, ast, os, re, subprocess, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import materials as M

HERE = os.path.dirname(os.path.abspath(__file__))
fails = []


def ok(label, good, detail=""):
    print(f"  {label:62s} {'ok' if good else 'FAILED'}{(' ' + detail) if detail else ''}")
    if not good:
        fails.append(label + (" " + detail if detail else ""))


# ----------------------------------------------------------------- 1. static
def static_scan():
    print("\n[1] every random number generator in the analysis scripts")
    skip = {"drugban", "results", ".git", "__pycache__"}
    rows = []
    for root, dirs, files in os.walk(HERE):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = os.path.join(root, f)
            src = open(path, encoding="utf-8").read()
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = ast.unparse(node.func)
                # a chained call such as default_rng(7).permutation(...) is one
                # expression: judge it by the generator at its base
                base = re.match(r"(np\.random\.(?:default_rng|RandomState)\([^)]*\))",
                                name)
                if base:
                    inner = base.group(1)
                    seeded = not inner.endswith("()")
                    rows.append(dict(file=os.path.relpath(path, HERE),
                                     line=node.lineno, call=name,
                                     seeded=bool(seeded)))
                    continue
                if name.endswith("default_rng") or name.endswith("RandomState"):
                    seeded = len(node.args) > 0 or any(
                        k.arg == "seed" for k in node.keywords)
                    rows.append(dict(file=os.path.relpath(path, HERE),
                                     line=node.lineno, call=name,
                                     seeded=bool(seeded)))
                elif name.startswith("np.random.") and not name.endswith(
                        ("default_rng", "RandomState")):
                    rows.append(dict(file=os.path.relpath(path, HERE),
                                     line=node.lineno, call=name, seeded=False))
                for k in node.keywords:
                    if k.arg in ("random_state", "seed"):
                        rows.append(dict(file=os.path.relpath(path, HERE),
                                         line=node.lineno,
                                         call=f"{name}({k.arg}=)",
                                         seeded=not (isinstance(k.value, ast.Constant)
                                                     and k.value.value is None)))
    R = pd.DataFrame(rows)
    print(f"  {len(R)} RNG constructions and seeded estimators in "
          f"{R.file.nunique()} files")
    bad = R[~R.seeded]
    ok("every generator and estimator is seeded", len(bad) == 0,
       "" if len(bad) == 0 else "\n" + bad.to_string(index=False))
    # the global generator must not be used
    g = R[R.call.str.startswith("np.random.") & ~R.call.str.contains("default_rng|RandomState")]
    ok("no use of the legacy global generator", len(g) == 0,
       "" if len(g) == 0 else str(sorted(set(g.file))))
    return R


# ---------------------------------------------------------------- 2. tables
def table_checks(res):
    print("\n[2] the released tables")
    S = pd.read_csv(f"{res}/catalysis_pretrained_summary.csv", index_col=0)
    for n, f in [("catalysis", "catalysis_summary.csv"),
                 ("catalysis, systems seen", "catalysis_pretrained_summary.csv"),
                 ("catalysis, relaxed", "catalysis_relaxed_summary.csv"),
                 ("materials", "materials_summary.csv"),
                 ("engineering", "nonmol_search_summary.csv")]:
        T = pd.read_csv(f"{res}/{f}")
        num = T.select_dtypes(float)
        ok(f"{n}: no missing values", bool(num.notna().all().all()))
        if {"pooled", "within", "between", "w"} <= set(T.columns):
            lhs = T.pooled.to_numpy()
            rhs = T.w * T.within + (1 - T.w) * T["between"]
            d = float(np.nanmax(np.abs(lhs - rhs)))
            # a table of fold averages cannot close exactly: the mean of
            # w*within + (1-w)*between is not the same function of the means
            # when w differs between folds.  The gap is bounded by the spread
            # of w across folds times the spread of (within - between).
            folded = "found" in T.columns and "n_scr" in T.columns
            ok(f"{n}: the identity closes in the table", d < (5e-3 if folded else 5e-4),
               f"max |diff| {d:.2e}" + (" (a table of fold averages)" if folded else ""))
        col = T.columns[0]
        prior = T[T[col].astype(str).str.contains("prior", case=False)] if col != "kind" else None
        if prior is not None and len(prior) and "within" in T:
            d = float(np.nanmax(np.abs(prior.within - 0.5)))
            ok(f"{n}: the prior scores exactly 0.500 within a group", d == 0.0,
               f"max |diff| {d:.1e}")
    sc = pd.read_csv(f"{res}/catalysis_groupseen_scores.csv.gz")
    ok("group-seen scores: one row per configuration of the loader's order",
       len(sc) == 65073)
    ok("group-seen scores: every configuration is in exactly one fold",
       bool(sc.fold.between(0, 4).all()) and len(sc.fold.unique()) == 5)
    ok("group-seen scores: no missing values", bool(sc.notna().all().all()))
    for k in ("Logistic", "Random forest", "Gradient boosting"):
        v = sc[k].to_numpy()
        ok(f"group-seen scores: {k} is not constant", float(v.std()) > 0)
    return S


# ----------------------------------------------------------- 3. determinism
def rerun(script, args, tag):
    out = f"/tmp/audit_{tag}"
    os.makedirs(out, exist_ok=True)
    for need in ("catalysis_groupseen_scores.csv.gz",):
        src = os.path.join(HERE, "results", need)
        if os.path.exists(src) and not os.path.exists(os.path.join(out, need)):
            import shutil; shutil.copy(src, os.path.join(out, need))
    cmd = [sys.executable, "-I", os.path.join(HERE, script)] + args + ["--out", out]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:]); print(r.stderr[-1500:])
    return out, r.returncode


def determinism(res, cache, preds, relax, quick):
    print("\n[3] determinism: the same script run again, against the released table")
    jobs = [("catalysis_relaxed.py",
             ["--relax", relax, "--preds", preds,
              "--anomaly", f"{preds}/../relax/anomalies.csv"],
             "relaxed", ["catalysis_relaxed_summary.csv",
                         "catalysis_relaxed_boot.csv",
                         "catalysis_relaxed_success_at_k.csv"])]
    if not quick:
        jobs.append(("materials.py", ["--cache", f"{cache}/mbd",
                                      "--repo", "/tmp/mbd/matbench-discovery"],
                     "materials", ["materials_summary.csv",
                                   "materials_decomposition.csv",
                                   "materials_inversions.csv"]))
        jobs.append(("nonmol_search.py", ["--cache", f"{cache}/nonmol"],
                     "nonmol", ["nonmol_search_summary.csv",
                                "nonmol_search_inversions.csv"]))
    for script, args, tag, files in jobs:
        out, code = rerun(script, args, tag)
        ok(f"{script} ran again", code == 0)
        if code != 0:
            continue
        for f in files:
            a = pd.read_csv(os.path.join(out, f))
            b = pd.read_csv(os.path.join(res, f))
            same_shape = a.shape == b.shape
            if not same_shape:
                ok(f"{f}: same shape", False, f"{a.shape} against {b.shape}")
                continue
            na = a.select_dtypes(float).to_numpy()
            nb = b.select_dtypes(float).to_numpy()
            exact = bool(np.array_equal(na, nb, equal_nan=True))
            d = float(np.nanmax(np.abs(na - nb))) if not exact else 0.0
            # One documented exception: the C-MAPSS logistic-regression fit is
            # ill-conditioned (895 L-BFGS iterations; permuting the rows of the
            # same data moves its coefficients by 1.6), so the solver's
            # summation order, which depends on the machine, moves its last
            # digits. The drift is below the precision printed in the SI and
            # changes no verdict; results/audit_rerun_drift.csv records it.
            drift_ok = False
            if not exact and f == "nonmol_search_summary.csv":
                moved = (np.abs(na - nb) > 1e-12).any(axis=1)
                rows = a.loc[moved, ["predictor", "candidate"]].drop_duplicates()
                drift_ok = (d < 1e-3 and len(rows) == 1
                            and rows.iloc[0].tolist() == ["Logistic", "C-MAPSS"])
            ok(f"{f}: identical to the released table", exact or drift_ok,
               "" if exact else
               f"max |diff| {d:.2e} (the documented C-MAPSS logistic drift)"
               if drift_ok else f"max |diff| {d:.2e}")


# ------------------------------------------------------------- 4. tie-break
def tiebreak(res, cache, preds, relax):
    print("\n[4] the random tie-break in the screening measures")
    import catalysis as C
    from sklearn.model_selection import KFold
    D = C.add_bulk_composition(C.load_oc20(cache + "/oc20"), cache + "/oc20")
    y, g = D.success.to_numpy(), D.system_id.to_numpy()
    fold = np.empty(len(D), dtype=int)
    for i, (_, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(D)):
        fold[te] = i
    prior = np.full(len(D), np.nan)
    for f in range(5):
        tr, te = fold != f, fold == f
        rate = D.loc[tr].groupby("system_id").success.mean()
        back = D.loc[tr].groupby("adsorbate").success.mean()
        prior[te] = (D.loc[te, "system_id"].map(rate)
                     .fillna(D.loc[te, "adsorbate"].map(back))
                     .fillna(float(D.loc[tr].success.mean()))).to_numpy()
    sc = pd.read_csv(f"{res}/catalysis_groupseen_scores.csv.gz")
    S = {"System prior": prior, "Logistic": sc["Logistic"].to_numpy(),
         "Random forest": sc["Random forest"].to_numpy(),
         "Gradient boosting": sc["Gradient boosting"].to_numpy()}
    rows = []
    for name, s in S.items():
        for stream in range(6):
            vals = []
            for f in range(5):
                m = fold == f
                v, _ = M.screen(y[m], s[m], g[m], 10,
                                np.random.default_rng(1000 * stream + 300 + f),
                                draws=20)
                vals.append(v)
            rows.append(dict(model=name, stream=stream, found=float(np.mean(vals))))
    T = pd.DataFrame(rows)
    spread = T.groupby("model").found.agg(["mean", "std", "min", "max"])
    spread["range"] = spread["max"] - spread["min"]
    print(spread.round(4).to_string())
    ok("the tie-break stream moves every predictor by less than 0.02 per ten",
       float(spread["range"].max()) < 0.02, f"largest range {spread['range'].max():.4f}")
    PT = pd.read_csv(f"{res}/catalysis_pretrained_summary.csv", index_col=0)
    pr = float(PT.loc["System prior", "found"])
    worst = float(spread.loc["System prior", "max"])
    pub = PT[PT.kind == "published"]
    n_now = int((pub.found > pr).sum())
    n_worst = int((pub.found > worst).sum())
    ok("the count of checkpoints the prior trails is the same at the stream's "
       "most favourable value", n_now == n_worst, f"{n_now} against {n_worst}")
    T.to_csv(f"{res}/audit_tiebreak_streams.csv", index=False)
    return T


# ------------------------------------------------------------- 5. bootstrap
def bootstrap_checks(res):
    print("\n[5] the bootstrap")
    B = pd.read_csv(f"{res}/audit_bootstrap_seeds.csv")
    per = B.groupby("model")[["inverts", "resolved", "resolved_bonferroni"]].sum()
    n = B.seed.nunique()
    ok(f"the same pairs invert under all {n} seeds",
       bool(((per.inverts == n) | (per.inverts == 0)).all()))
    ok(f"every inverting pair resolves under all {n} seeds",
       int((per.resolved == n).sum()) == int((per.inverts == n).sum()),
       f"{int((per.resolved == n).sum())} of {int((per.inverts == n).sum())}")
    w = B.groupby("model")[["pooled_lo", "pooled_hi", "found_lo", "found_hi"]]
    rng_p = float((w.max().pooled_hi - w.min().pooled_lo).max())
    rng_f = float((w.max().found_hi - w.min().found_lo).max())
    print(f"  widest interval across seeds: pooled {rng_p:.4f}, "
          f"successes per ten {rng_f:.4f}")
    # common random numbers: the released code evaluates both members of a pair
    # on the same resample, so a paired difference has a smaller spread than
    # the difference of two independent bootstraps would.  Check the recorded
    # intervals are narrower than the sum of the two marginal widths.
    S = pd.read_csv(f"{res}/catalysis_bootstrap.csv")
    if {"model", "quantity", "lo", "hi"} <= set(S.columns):
        G = pd.read_csv(f"{res}/catalysis_gain_vs_prior.csv").set_index("model")
        marg = S[S.quantity == "pooled"].set_index("model")
        for m in G.index:
            if m in marg.index and "Adsorbate prior" in marg.index:
                paired = G.loc[m, "pooled_hi"] - G.loc[m, "pooled_lo"]
                indep = ((marg.loc[m, "hi"] - marg.loc[m, "lo"]) ** 2
                         + (marg.loc["Adsorbate prior", "hi"]
                            - marg.loc["Adsorbate prior", "lo"]) ** 2) ** 0.5
                ok(f"paired interval is narrower than the independent one, {m}",
                   paired < indep, f"{paired:.4f} against {indep:.4f}")


def energy_noise(res, cache, preds, n_draws=20, eps=1e-4):
    """Floating-point reproducibility of the GPU scores.

    Inference draws no random number, but a batch's scatter-add order depends
    on how configurations fall into batches, and the released runs used batch
    sizes of 16 down to 1 (the adaptive halving).  Rerunning one checkpoint at
    batch 1 and at batch 7 moved its energies by at most 8.6e-5 eV.  Here every
    released energy is perturbed by that much, uniformly, and every reported
    quantity recomputed, to see whether a difference of that size can move a
    verdict.  The success label is fixed by the DFT relaxation and cannot move:
    its tolerance is 0.1 eV, a thousand times larger."""
    print(f"\n[6] floating-point noise in the GPU energies "
          f"(+/-{eps:.0e} eV, {n_draws} draws)")
    import catalysis as C
    from sklearn.model_selection import KFold
    D = C.add_bulk_composition(C.load_oc20(cache + "/oc20"), cache + "/oc20")
    y, g = D.success.to_numpy(), D.system_id.to_numpy()
    fold = np.empty(len(D), dtype=int)
    for i, (_, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(D)):
        fold[te] = i
    key = pd.MultiIndex.from_arrays([D.system_id, D.config_id])
    PT = pd.read_csv(f"{res}/catalysis_pretrained_summary.csv", index_col=0)
    pub = PT[PT.kind == "published"]
    E = {}
    for f in sorted(os.listdir(preds)):
        if f.endswith(".csv") and f[:-4] in pub.index:
            p = pd.read_csv(os.path.join(preds, f)).set_index(
                ["system_id", "config_id"]).energy.reindex(key)
            if p.notna().all():
                E[f[:-4]] = p.to_numpy()
    print(f"  {len(E)} checkpoints")
    prior_found = float(PT.loc["System prior", "found"])
    prior_pooled = float(PT.loc["System prior", "pooled"])
    rng = np.random.default_rng(11)
    rows = []
    for d in range(n_draws):
        for k, e in E.items():
            s_ = -(e + rng.uniform(-eps, eps, len(e)))
            po, fo = [], []
            for f in range(5):
                m = fold == f
                p, _, _, _ = M.decompose(y[m], s_[m], g[m])
                fd, _ = M.screen(y[m], s_[m], g[m], 10,
                                 np.random.default_rng(300 + f), draws=5)
                po.append(p); fo.append(fd)
            rows.append(dict(draw=d, model=k, pooled=float(np.mean(po)),
                             found=float(np.mean(fo))))
    N = pd.DataFrame(rows)
    N.to_csv(f"{res}/audit_energy_noise.csv", index=False)
    per = N.groupby("model").agg(pooled_min=("pooled", "min"),
                                 pooled_max=("pooled", "max"),
                                 found_min=("found", "min"),
                                 found_max=("found", "max"))
    per["pooled_released"] = pub.pooled
    per["found_released"] = pub.found
    per["pooled_range"] = per.pooled_max - per.pooled_min
    per["found_range"] = per.found_max - per.found_min
    print(per[["pooled_released", "pooled_range", "found_released",
               "found_range"]].round(5).to_string())
    ok("no checkpoint's pooled AUROC reaches the prior's under the noise",
       bool((per.pooled_max < prior_pooled).all()),
       f"largest {per.pooled_max.max():.4f} against {prior_pooled:.4f}")
    inv = per[(per.found_min > prior_found)]
    ok("the same 23 checkpoints recover more than the prior at every draw",
       len(inv) == 23, f"{len(inv)} of {len(per)}")
    ok("the one checkpoint that does not invert still does not",
       bool((per.loc[per.found_max < prior_found].index == "SchNet-S2EF-OC20-200k").all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=os.path.join(
        os.environ.get("CS_WORKDIR", "."), ".cache"))
    ap.add_argument("--preds", required=True)
    ap.add_argument("--relax", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated section numbers")
    a = ap.parse_args()
    want = set(a.only.split(",")) if a.only else {"1", "2", "3", "4", "5", "6"}
    if "1" in want:
        R = static_scan()
        R.to_csv(f"{a.out}/audit_rng_inventory.csv", index=False)
    if "2" in want:
        table_checks(a.out)
    if "3" in want:
        determinism(a.out, a.cache, a.preds, a.relax, a.quick)
    if "4" in want:
        tiebreak(a.out, a.cache, a.preds, a.relax)
    if "5" in want:
        bootstrap_checks(a.out)
    if "6" in want:
        energy_noise(a.out, a.cache, a.preds)
    print("\n" + ("RANDOMNESS AUDIT PASSED" if not fails
                  else f"RANDOMNESS AUDIT: {len(fails)} FAILURES"))
    for f in fails:
        print("  -", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
