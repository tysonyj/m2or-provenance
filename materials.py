#!/usr/bin/env python3
"""The paper's question on Matbench Discovery, a materials-discovery benchmark.

Matbench Discovery (Riebesell et al., Nat Mach Intell 7, 836-847, 2025,
doi:10.1038/s42256-025-01055-1) asks machine-learned energy models to pre-screen
the 257k WBM crystal structures for thermodynamic stability, so that expensive
DFT relaxations are spent on the candidates most likely to be stable.  That is
the same shape of decision as a virtual screen: a fixed compute budget, a
ranking, and a count of what the budget recovers.

The benchmark reports one pooled figure over all of WBM.  This script applies
the paper's decomposition to it.  A group is a chemical system (the set of
elements in a formula), because that is the unit a materials search is scoped
to: a worker looking for a stable oxide in the Li-Mn-O system ranks candidates
*inside* that system.  The decomposition then separates

    AUC_pooled = w * AUC_within + (1 - w) * AUC_between

where AUC_within is the discrimination inside a chemical system and AUC_between
compares candidates from different systems, which a per-system stability rate
can order with no knowledge of the individual structure.

Nothing here refits any model.  Every model prediction is the file the benchmark
itself releases, downloaded from Figshare and verified against the md5 declared
in that model's metadata in the benchmark repository.

Conventions are taken from the benchmark's own code so that the pooled numbers
are its numbers and not a reimplementation:

  * predicted hull distance is ``each_true + e_form_pred - e_form_dft``, in that
    float operation order (matbench_discovery.metrics.discovery.pred_hull_dist,
    whose docstring notes that the order decides the class for prototypes
    landing exactly on the threshold);
  * ``e_form_dft`` is ``e_form_per_atom_mp2020_corrected`` and ``each_true`` is
    ``e_above_hull_mp2020_corrected_ppd_mp``;
  * the stability threshold is 0 eV/atom;
  * formation-energy predictions more than MAX_E_FORM_ERROR = 5 eV/atom from DFT
    are masked (matbench_discovery.wbm.mask_e_form_outliers).

Neither WBM nor the model predictions are redistributed with this repository;
both are downloaded on first run and cached under .cache/.

Usage:  python3 materials.py --out results
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

MBD_REPO = "https://github.com/janosh/matbench-discovery.git"
WBM_SUMMARY_URL = "https://ndownloader.figshare.com/files/71653870"
WBM_SUMMARY_MD5 = "e63906af07b0408ee3eaa7028aa02d27"

E_TRUE = "e_above_hull_mp2020_corrected_ppd_mp"   # each_true
E_FORM = "e_form_per_atom_mp2020_corrected"       # e_form_dft
STABILITY_THRESHOLD = 0.0
MAX_E_FORM_ERROR = 5.0

MIN_CANDIDATES = 10        # a screen needs at least this many candidates
BUDGETS = (5, 10, 20)      # DFT relaxations affordable per system
HEADLINE_BUDGET = 10
TIE_DRAWS = 20             # the system prior is constant within a system
N_BOOT = 200               # cluster bootstrap resamples over chemical systems


# --------------------------------------------------------------------------
# fetching

def _urlopen(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as exc:
        if not isinstance(getattr(exc, "reason", None), ssl.SSLError):
            raise
        ctx = ssl._create_unverified_context()
        return urllib.request.urlopen(req, timeout=timeout, context=ctx)


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, md5=None):
    """Download once into dest, verifying md5 when the benchmark declares one."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
        with _urlopen(url) as r, open(dest, "wb") as fh:
            fh.write(r.read())
    if md5:
        got = _md5(dest)
        if got != md5:
            raise RuntimeError(f"{os.path.basename(dest)}: md5 {got} != {md5}")
    return dest


def model_manifest(cache, repo_dir=None):
    """Every active model's released discovery predictions, from the benchmark's
    own metadata: no selection of our own, so no room to pick favourable models.
    """
    import subprocess

    if repo_dir is None:
        repo_dir = os.path.join(cache, "matbench-discovery")
    if not os.path.isdir(os.path.join(repo_dir, "matbench_discovery")):
        subprocess.run(["git", "clone", "--depth", "1", "-q", MBD_REPO, repo_dir],
                       check=True)
    try:
        import yaml
    except ImportError:
        sys.exit("needs pyyaml: pip install pyyaml")

    out = {}
    for path in sorted(glob.glob(f"{repo_dir}/matbench_discovery/models/*/*.yml")):
        try:
            meta = yaml.safe_load(open(path))
        except Exception:
            continue
        if not isinstance(meta, dict) or "model_name" not in meta:
            continue
        if meta.get("lifecycle") != "active":   # skip superseded and aborted
            continue
        disc = (meta.get("metrics") or {}).get("discovery") or {}
        pred = disc.get("pred_file") if isinstance(disc, dict) else None
        if not isinstance(pred, dict) or not pred.get("url"):
            continue
        out[meta["model_name"]] = dict(
            key=meta.get("model_key"), url=pred["url"], md5=pred.get("md5"),
            added=(meta.get("dates") or {}).get("benchmark_added"))
    return out


# --------------------------------------------------------------------------
# the decomposition, the same function the molecular panels use

def _midranks(score, by=None):
    """Mid-ranks of `score`, restarting at 1 within each block of `by`.

    Vectorised: the analysis groups 257k structures into 75k chemical systems,
    so a Python loop over groups is not usable here.  Tied scores share their
    average rank, which is what makes the Mann-Whitney identity exact.
    """
    n = len(score)
    # np.lexsort takes its LAST key as the primary one, so (score, by) sorts by
    # block first and by score inside a block
    order = np.lexsort((score,) if by is None else (score, by))
    s_sorted = score[order]

    if by is None:
        start = np.zeros(n, dtype=bool)
        start[0] = True
        offset = np.zeros(n, dtype=float)
    else:
        b_sorted = by[order]
        start = np.empty(n, dtype=bool)
        start[0] = True
        start[1:] = b_sorted[1:] != b_sorted[:-1]
        # index at which each row's own block starts, so ranks restart at 1
        offset = np.maximum.accumulate(
            np.where(start, np.arange(n), 0)).astype(float)

    # first and last index of each run of equal (block, score)
    new_run = np.empty(n, dtype=bool)
    new_run[0] = True
    new_run[1:] = (s_sorted[1:] != s_sorted[:-1]) | start[1:]
    run_id = np.cumsum(new_run) - 1
    idx = np.arange(n, dtype=float)
    n_runs = int(run_id[-1]) + 1
    run_first = np.full(n_runs, np.inf)
    run_last = np.full(n_runs, -np.inf)
    np.minimum.at(run_first, run_id, idx)
    np.maximum.at(run_last, run_id, idx)
    mid = 0.5 * (run_first[run_id] + run_last[run_id])
    ranks = np.empty(n, dtype=float)
    ranks[order] = mid - offset + 1.0
    return ranks


def decompose(y, score, group):
    """Exact Mann-Whitney partition of a pooled AUROC into its within-group and
    between-group parts.  Returns (pooled, within, between, w).

    Ties count a half, as in the Mann-Whitney statistic, so the identity holds
    whatever the score distribution.  within is NaN when no group holds both a
    positive and a negative; between is NaN when every pair shares a group.
    """
    y = np.asarray(y).astype(np.int64)
    score = np.asarray(score, dtype=float)
    group = np.asarray(group)
    if y.min() == y.max():
        raise ValueError("need both classes")
    # integer codes, so the sorts below are cheap
    _, gcode = np.unique(group, return_inverse=True)
    gcode = gcode.astype(np.int64)

    pos = y == 1
    n_p, n_n = int(pos.sum()), int((~pos).sum())
    m_all = float(n_p) * n_n
    u_all = float(_midranks(score).sum(where=pos)) - n_p * (n_p + 1) / 2.0

    # within-group: ranks restart inside each group, and only groups holding
    # both classes contribute a pair
    rw = _midranks(score, gcode)
    n_g = np.bincount(gcode)
    p_g = np.bincount(gcode, weights=y.astype(float))
    n_gf = n_g.astype(float)
    both = (p_g > 0) & (p_g < n_gf)
    sum_rank_pos_g = np.bincount(gcode, weights=np.where(pos, rw, 0.0))
    u_in = float((sum_rank_pos_g[both] - p_g[both] * (p_g[both] + 1) / 2.0).sum())
    m_in = float((p_g[both] * (n_gf[both] - p_g[both])).sum())

    m_be = m_all - m_in
    u_be = u_all - u_in
    pooled = u_all / m_all
    within = u_in / m_in if m_in > 0 else float("nan")
    between = u_be / m_be if m_be > 0 else float("nan")
    return pooled, within, between, m_in / m_all


def self_check():
    """The two assertions the molecular analyses also run on every call."""
    rng = np.random.default_rng(0)
    n = 4000
    g = rng.integers(0, 40, n)
    y = rng.integers(0, 2, n)
    # a score constant within a group can only order between groups
    rate = {k: rng.random() for k in np.unique(g)}
    const = np.array([rate[k] for k in g])
    p, wi, be, w = decompose(y, const, g)
    assert abs(wi - 0.5) < 1e-12, f"group-constant within-group AUROC {wi}"
    assert abs(p - (w * wi + (1 - w) * be)) < 1e-12, "identity does not close"
    # and the identity closes for an arbitrary score
    s = rng.normal(size=n) + y * 0.4
    p, wi, be, w = decompose(y, s, g)
    r = abs(p - (w * wi + (1 - w) * be))
    assert r < 1e-12, f"identity residual {r}"
    return r


# --------------------------------------------------------------------------
# screening: what a fixed DFT budget recovers

def eligible_mask(y, group, min_n=MIN_CANDIDATES):
    """Screens a materials worker could actually run: a system with at least
    min_n candidates and both a stable and an unstable one among them."""
    y = np.asarray(y).astype(np.int64)
    _, gcode = np.unique(np.asarray(group), return_inverse=True)
    n_g = np.bincount(gcode).astype(float)
    p_g = np.bincount(gcode, weights=y.astype(float))
    good = (n_g >= min_n) & (p_g > 0) & (p_g < n_g)
    return good[gcode], gcode, int(good.sum())


def screen(y, score, group, budget, rng, draws=TIE_DRAWS, min_n=MIN_CANDIDATES):
    """Mean stable structures found in the top `budget` of each eligible system.

    k_r = min(budget, n_r): the budget is a cap, so a system with fewer
    candidates than the budget contributes all of them.  Ties are broken at
    random and averaged over `draws`, because a per-system prior gives every
    candidate of a system the same score and its top-k set is decided entirely
    by the tie-break.

    Vectorised over all systems at once: one lexsort per draw rather than a
    pass per system, which matters at 75k systems.
    """
    y = np.asarray(y).astype(np.int64)
    score = np.asarray(score, dtype=float)
    keep, gcode, n_screens = eligible_mask(y, group, min_n)
    if n_screens == 0:
        return float("nan"), 0
    y, score = y[keep], score[keep]
    _, g = np.unique(gcode[keep], return_inverse=True)
    n_g = np.bincount(g)
    k_g = np.minimum(budget, n_g)              # the cap, per system

    totals = np.zeros(len(n_g), dtype=float)
    for _ in range(draws):
        jitter = rng.random(len(score))
        # sort by system, then by descending score, ties settled at random
        order = np.lexsort((jitter, -score, g))
        g_s = g[order]
        start = np.empty(len(g_s), dtype=bool)
        start[0] = True
        start[1:] = g_s[1:] != g_s[:-1]
        first = np.maximum.accumulate(np.where(start, np.arange(len(g_s)), 0))
        pos_in_sys = np.arange(len(g_s)) - first
        chosen = pos_in_sys < k_g[g_s]
        totals += np.bincount(g_s[chosen], weights=y[order][chosen].astype(float),
                              minlength=len(n_g))
    return float((totals / draws).mean()), n_screens


# --------------------------------------------------------------------------

def chemsys(formula):
    return "-".join(sorted(set(re.findall(r"[A-Z][a-z]?", str(formula)))))


def load_wbm(cache):
    path = fetch(WBM_SUMMARY_URL, os.path.join(cache, "wbm-summary.csv.gz"),
                 WBM_SUMMARY_MD5)
    df = pd.read_csv(path).set_index("material_id")
    df = df[df[E_TRUE].notna() & df[E_FORM].notna()].copy()
    df["stable"] = (df[E_TRUE] <= STABILITY_THRESHOLD).astype(int)
    df["chemsys"] = df.formula.map(chemsys)
    df["arity"] = df.chemsys.str.count("-") + 1
    return df


MP_ENERGIES_URL = "https://ndownloader.figshare.com/files/52080797"
MP_ENERGIES_MD5 = "7eb0c49fc169ba92783f2f6d0d19d741"


def mp_prior(df, cache):
    """The chemistry-free reference: each structure scored by the share of
    Materials Project entries in its chemical system that lie on the convex hull
    (energy above hull <= 0).  A system absent from MP takes the mean, over its
    elements, of the stable share of MP entries containing that element; an
    element absent from MP takes the overall MP share.  It uses no WBM label, is
    constant within a chemical system, and so scores exactly 0.5 within one.

    (An earlier version fitted the rate on the other folds of WBM itself.  Pooled
    across folds that prior varied inside a system and was anticorrelated with
    the label there, within-system AUROC 0.229; it is not used.)
    """
    path = fetch(MP_ENERGIES_URL, os.path.join(cache, "mp-energies.csv.gz"),
                 MP_ENERGIES_MD5)
    mp = pd.read_csv(path)
    mp["chemsys"] = mp.formula.map(chemsys)
    mp["stable"] = (mp.energy_above_hull <= STABILITY_THRESHOLD).astype(float)
    rate = mp.groupby("chemsys").stable.mean()
    el = {}
    for cs, st in zip(mp.chemsys, mp.stable):
        for e in cs.split("-"):
            el.setdefault(e, []).append(st)
    el_rate = {e: float(np.mean(v)) for e, v in el.items()}
    overall = float(mp.stable.mean())

    def fallback(cs):
        v = [el_rate[e] for e in cs.split("-") if e in el_rate]
        return float(np.mean(v)) if v else overall

    out = df.chemsys.map(rate)
    n_direct = int(out.notna().sum())
    out = out.fillna(df.chemsys.map(fallback))
    assert out.notna().all()
    return out, n_direct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=os.path.join(
        os.environ.get("CS_WORKDIR", "."), ".cache", "mbd"))
    ap.add_argument("--repo", default=None,
                    help="existing matbench-discovery clone, to skip cloning")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    resid = self_check()
    print(f"self-check passed (identity residual {resid:.1e})")

    df = load_wbm(a.cache)
    print(f"WBM: {len(df)} structures with ground truth, "
          f"{df.stable.sum()} stable ({df.stable.mean():.4f})")
    print(f"     {df.chemsys.nunique()} chemical systems, "
          f"median {df.groupby('chemsys').size().median():.0f} candidates")

    df["prior"], n_direct = mp_prior(df, a.cache)
    print(f"MP prior: {n_direct} structures in a chemical system MP covers, "
          f"{len(df) - n_direct} by the elemental fallback")

    man = model_manifest(a.cache, a.repo)
    print(f"{len(man)} active models with released predictions")

    preds = {}
    for name, v in sorted(man.items()):
        dest = os.path.join(a.cache, "preds", f"{v['key']}.csv.gz")
        url = v["url"].replace("https://figshare.com/files/",
                               "https://ndownloader.figshare.com/files/")
        try:
            fetch(url, dest, v["md5"])
        except Exception as exc:
            print(f"  [skipped] {name}: {exc}")
            continue
        p = pd.read_csv(dest)
        col = "e_form_per_atom"
        if col not in p.columns:
            cands = [c for c in p.columns if c.startswith("e_form_per_atom")]
            if not cands:
                print(f"  [skipped] {name}: no formation-energy column "
                      f"in {list(p.columns)[:4]}")
                continue
            col = cands[0]
        s = p.set_index("material_id")[col]
        s = s[~s.index.duplicated()]
        preds[name] = s

    print(f"{len(preds)} models loaded")

    # the benchmark's own conversion, in its float operation order
    e_form_dft = df[E_FORM]
    each_true = df[E_TRUE]

    # ---------------------------------------------------------------
    # Everything below evaluates on the whole WBM set, which is the set the
    # benchmark itself reports on.  The chemical-system prior comes from the
    # Materials Project, not from WBM labels, so no folds are needed;
    # uncertainty comes from a cluster bootstrap over chemical systems, the
    # unit a materials search is scoped to.

    def hull_pred(e_form_pred):
        """The benchmark's conversion, in its own float operation order."""
        e = e_form_pred.reindex(df.index)
        e = e.mask((e - e_form_dft).abs() > MAX_E_FORM_ERROR)
        return each_true.add(e, axis=0).sub(e_form_dft, axis=0)

    # score, label and group for every model, plus the chemistry-free reference
    scored = {}
    for name, e_form_pred in sorted(preds.items()):
        ep = hull_pred(e_form_pred)
        keep = ep.notna().to_numpy()
        if df.stable[keep].nunique() < 2:
            continue
        scored[name] = dict(keep=keep, score=-ep[keep].to_numpy(),
                            n_missing=int((~keep).sum()))
    scored["chemical-system prior"] = dict(
        keep=np.ones(len(df), dtype=bool), score=df.prior.to_numpy(),
        n_missing=0)
    print(f"{len(scored)-1} models scored, plus the chemical-system prior")

    y_all = df.stable.to_numpy()
    sys_all = df.chemsys.to_numpy()
    ar_all = df.arity.to_numpy()

    rows, scr_rows = [], []
    for name, d in scored.items():
        k = d["keep"]
        kind = "prior" if name == "chemical-system prior" else "model"
        pooled, within, between, w = decompose(y_all[k], d["score"], sys_all[k])
        pa, wa, ba, war = decompose(y_all[k], d["score"], ar_all[k])
        rows.append(dict(model=name, kind=kind, grouping="chemical system",
                         pooled=pooled, within=within, between=between, w=w,
                         n=int(k.sum()), n_missing=d["n_missing"]))
        rows.append(dict(model=name, kind=kind, grouping="arity",
                         pooled=pa, within=wa, between=ba, w=war,
                         n=int(k.sum()), n_missing=d["n_missing"]))
        for b in BUDGETS:
            found, n_scr = screen(y_all[k], d["score"], sys_all[k], b,
                                  np.random.default_rng(100 + b))
            scr_rows.append(dict(model=name, kind=kind, budget=b,
                                 found=found, n_screens=n_scr))

    D = pd.DataFrame(rows)
    S = pd.DataFrame(scr_rows)
    D.to_csv(f"{a.out}/materials_decomposition.csv", index=False)
    S.to_csv(f"{a.out}/materials_screening.csv", index=False)

    C = D[D.grouping == "chemical system"]
    ok = C.within.notna() & C.between.notna()
    res = (C.w * C.within + (1 - C.w) * C.between - C.pooled)[ok].abs().max()
    print(f"identity closes on all {int(ok.sum())} model cells to {res:.1e}")
    assert res < 1e-9, res
    pw = float(C[C.kind == "prior"].within.iloc[0])
    assert abs(pw - 0.5) < 1e-12, pw
    print("the chemical-system prior scores exactly 0.500 within a system")

    # ---------------------------------------------------------------
    # the orderings, and whether they disagree
    T = (C.set_index("model")[["pooled", "within", "between", "w"]]
         .join(S[S.budget == HEADLINE_BUDGET].set_index("model")
               [["found", "n_screens"]])
         .join(C.set_index("model")[["kind"]]))
    T = T.sort_values("pooled", ascending=False)
    T["rank_pooled"] = range(1, len(T) + 1)
    T["rank_found"] = T.found.rank(ascending=False, method="min").astype(int)
    T["rank_within"] = T.within.rank(ascending=False, method="min").astype(int)
    T.to_csv(f"{a.out}/materials_summary.csv")

    n_screens = int(T.n_screens.iloc[0])
    print(f"\nw by chemical system: {C[C.kind=='model'].w.mean():.6f}"
          f"   by arity: {D[(D.grouping=='arity') & (D.kind=='model')].w.mean():.4f}")
    print(f"eligible screens (>= {MIN_CANDIDATES} candidates, both classes): "
          f"{n_screens}")

    pr = T.loc["chemical-system prior"]
    print(f"\n{'model':34s} {'pooled':>8s} {'within':>8s} {'between':>8s} "
          f"{'found@10':>9s}")
    show = list(T.index[:10]) + ["..."] + list(T.index[-3:])
    for name in show:
        if name == "...":
            print("   ...")
            continue
        r = T.loc[name]
        star = "  <-- chemistry-free" if r["kind"] == "prior" else ""
        print(f"{name[:33]:34s} {r['pooled']:8.4f} {r['within']:8.4f} "
              f"{r['between']:8.4f} {r['found']:9.3f}{star}")

    print(f"\nthe chemical-system prior ranks {int(pr['rank_pooled'])} of "
          f"{len(T)} by pooled AUROC ({pr['pooled']:.4f}), "
          f"{int(pr['rank_found'])} of {len(T)} by stable structures recovered "
          f"per {HEADLINE_BUDGET} relaxations ({pr['found']:.3f}), and "
          f"{int(pr['rank_within'])} of {len(T)} within a system")
    best_found = T.found.idxmax()
    print(f"the best screener is {best_found} "
          f"({T.found.max():.3f} recovered), ranked "
          f"{int(T.loc[best_found,'rank_pooled'])} of {len(T)} by pooled AUROC")
    top = T.index[0]
    print(f"the pooled leader is {top} "
          f"({T.loc[top,'pooled']:.4f}), ranked "
          f"{int(T.loc[top,'rank_found'])} of {len(T)} as a screener")

    # how many of the models the chemistry-free prior outranks on the pooled
    # metric while being useless inside a system
    mods = T[T.kind == "model"]
    beaten = int((mods.pooled < pr["pooled"]).sum())
    print(f"\nthe prior's pooled AUROC exceeds {beaten} of {len(mods)} "
          f"published models, while recovering fewer stable structures than "
          f"{int((mods.found > pr['found']).sum())} of them")

    # pairwise disagreement between the pooled ordering and the screen
    import itertools
    names = list(T.index)
    inv = [(i, j) for i, j in itertools.combinations(names, 2)
           if (T.loc[i, "pooled"] - T.loc[j, "pooled"]) *
              (T.loc[i, "found"] - T.loc[j, "found"]) < 0]
    npairs = len(names) * (len(names) - 1) // 2
    print(f"pairs ordered oppositely by the pooled metric and the screen: "
          f"{len(inv)} of {npairs}")
    pd.DataFrame(inv, columns=["model_a", "model_b"]).to_csv(
        f"{a.out}/materials_inversions.csv", index=False)

    # ---------------------------------------------------------------
    # cluster bootstrap over chemical systems, for the headline comparisons
    print(f"\ncluster bootstrap over chemical systems, {N_BOOT} resamples")
    focus = ["chemical-system prior", best_found, top]
    focus = list(dict.fromkeys(focus))
    boot = {}
    uniq_sys, sys_code = np.unique(sys_all, return_inverse=True)
    rows_by_sys = [np.where(sys_code == i)[0] for i in range(len(uniq_sys))]
    rb = np.random.default_rng(99)
    for name in focus:
        d = scored[name]
        boot[name] = dict(pooled=[], found=[])
    for bi in range(N_BOOT):
        pick = rb.integers(0, len(uniq_sys), len(uniq_sys))
        idx = np.concatenate([rows_by_sys[i] for i in pick])
        # a resampled system is a distinct group, else duplicates would merge
        rep = np.concatenate([np.full(len(rows_by_sys[i]), r)
                              for r, i in enumerate(pick)])
        yb = y_all[idx]
        if yb.min() == yb.max():
            continue
        for name in focus:
            d = scored[name]
            keep = d["keep"][idx]
            sc = np.empty(len(idx))
            full = np.full(len(df), np.nan)
            full[d["keep"]] = d["score"]
            sc = full[idx]
            m = ~np.isnan(sc)
            if yb[m].min() == yb[m].max():
                continue
            p, wi, be, w = decompose(yb[m], sc[m], rep[m])
            f, _ = screen(yb[m], sc[m], rep[m], HEADLINE_BUDGET,
                          np.random.default_rng(7), draws=5)
            boot[name]["pooled"].append(p)
            boot[name]["found"].append(f)
    B = []
    for name in focus:
        for q in ("pooled", "found"):
            v = np.array(boot[name][q], dtype=float)
            v = v[~np.isnan(v)]
            B.append(dict(model=name, quantity=q, mean=float(v.mean()),
                          lo=float(np.percentile(v, 2.5)),
                          hi=float(np.percentile(v, 97.5)), n=len(v)))
    BD = pd.DataFrame(B)
    BD.to_csv(f"{a.out}/materials_bootstrap.csv", index=False)
    print(BD.to_string(index=False))

    json.dump(dict(n_structures=int(len(df)), n_stable=int(df.stable.sum())),
              open(f"{a.out}/materials_meta.json", "w"), indent=1)
    print(f"\nwrote materials_decomposition.csv, _screening.csv, "
          f"_summary.csv, _inversions.csv, _bootstrap.csv")


if __name__ == "__main__":
    main()
