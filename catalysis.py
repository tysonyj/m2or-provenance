#!/usr/bin/env python3
"""The paper's question on OC20-Dense, the AdsorbML adsorption-energy benchmark.

AdsorbML (Lan et al., npj Comput Mater 9, 172, 2023, doi:10.1038/s41524-023-01121-5)
asks which adsorbate placements on a catalyst surface to relax with DFT in order
to find the global-minimum adsorption energy.  Each DFT relaxation costs hours,
so the decision is the same shape as a virtual screen: a fixed compute budget, a
ranking of candidates, and a count of what the budget recovers.

The group here is an adsorbate+surface system, because that is the unit the
decision is scoped to: a catalysis worker studying *C*C on mp-20112(201) chooses
which of that system's placements to relax.  The decomposition then separates

    AUC_pooled = w * AUC_within + (1 - w) * AUC_between

where AUC_within is the discrimination among placements of one system -- the
quantity the decision needs -- and AUC_between compares placements belonging to
different systems, which a per-system success rate can order without looking at
the placement at all.

Data: OC20-Dense, released under CC-BY-4.0 by the Open Catalyst Project.  Only
the released mapping and DFT target files are used (about 19 MB), not the 9.8 GB
of structures, and each is verified against the md5 published in the fairchem
repository.  Nothing is redistributed here; the files are downloaded on first
run and cached under .cache/.

The learners are the three the paper fits elsewhere, at the same settings, on
features taken from the released metadata alone -- no graph network and no
structure relaxation, because the claim concerns what the metric weights and not
which model is best at catalysis.

Usage:  python3 catalysis.py --out results
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pickle
import re
import ssl
import tarfile
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

MAPPINGS_URL = ("https://dl.fbaipublicfiles.com/opencatalystproject/data/"
                "adsorbml/oc20_dense_mappings.tar.gz")
# md5 of each released file, as published in the fairchem repository.  The
# tarball's own md5 is not checked: it is regenerated on the host and its gzip
# header differs, while these five files are the data and do match.
INNER_MD5 = {
    "oc20dense_mapping.pkl":      "3e26c3bcef01ccfc9b001931065ea6e6",
    "oc20dense_targets.pkl":      "fd589b013b72e62e11a6b2a5bd1d323c",
    "oc20dense_ref_energies.pkl": "b07c64158e4bfa5f7b9bf6263753ecc5",
}
MP_ENERGIES_URL = "https://ndownloader.figshare.com/files/52080797"
MP_ENERGIES_MD5 = "7eb0c49fc169ba92783f2f6d0d19d741"

SUCCESS_TOL = 0.1       # eV, AdsorbML's own success window below the minimum
N_FOLDS = 5
SEED = 0
MIN_CANDIDATES = 10
BUDGETS = (5, 10, 20)
HEADLINE_BUDGET = 10
TIE_DRAWS = 20
N_BOOT = 1000


def _urlopen(url, timeout=600):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as exc:
        if not isinstance(getattr(exc, "reason", None), ssl.SSLError):
            raise
        return urllib.request.urlopen(req, timeout=timeout,
                                      context=ssl._create_unverified_context())


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, md5=None):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
        with _urlopen(url) as r, open(dest, "wb") as fh:
            fh.write(r.read())
    if md5 and _md5(dest) != md5:
        raise RuntimeError(f"{os.path.basename(dest)}: md5 mismatch")
    return dest


def load_oc20(cache):
    tgz = os.path.join(cache, "oc20_dense_mappings.tar.gz")
    if not all(os.path.exists(os.path.join(cache, f)) for f in INNER_MD5):
        fetch(MAPPINGS_URL, tgz)
        with tarfile.open(tgz) as tf:
            tf.extractall(cache, filter="data")
    for fn, want in INNER_MD5.items():
        got = _md5(os.path.join(cache, fn))
        if got != want:
            raise RuntimeError(f"{fn}: md5 {got} != published {want}")

    mapping = pickle.load(open(os.path.join(cache, "oc20dense_mapping.pkl"), "rb"))
    targets = pickle.load(open(os.path.join(cache, "oc20dense_targets.pkl"), "rb"))
    meta = {(v["system_id"], v["config_id"]): v for v in mapping.values()}

    rows = []
    for sysid, lst in targets.items():
        for cfg, e in lst:
            m = meta.get((sysid, cfg))
            if m is None:
                continue
            x, y, z = (list(np.ravel(m["adsorption_site"]))[:3] + [np.nan] * 3)[:3]
            rows.append(dict(
                system_id=sysid, config_id=cfg, energy=float(e),
                adsorbate=m["adsorbate"], mpid=m["mpid"],
                h=int(m["miller_idx"][0]), k=int(m["miller_idx"][1]),
                l=int(m["miller_idx"][2]), shift=float(m["shift"]),
                top=bool(m["top"]), heuristic=int(str(cfg).startswith("heur")),
                site_x=float(x), site_y=float(y), site_z=float(z)))
    D = pd.DataFrame(rows)
    # AdsorbML counts a placement a success when it lands within SUCCESS_TOL of
    # the system's DFT global minimum
    D["e_min"] = D.groupby("system_id").energy.transform("min")
    D["success"] = (D.energy <= D.e_min + SUCCESS_TOL).astype(int)
    return D


def add_bulk_composition(D, cache):
    """Elemental make-up of the bulk, from the Materials Project entry the
    system's mpid names.  This is chemistry a worker has before any relaxation."""
    p = fetch(MP_ENERGIES_URL, os.path.join(cache, "mp-energies.csv.gz"),
              MP_ENERGIES_MD5)
    mp = pd.read_csv(p)[["material_id", "formula"]].drop_duplicates("material_id")
    f = dict(zip(mp.material_id, mp.formula))
    D["bulk_formula"] = D.mpid.map(f)
    return D


def elements(s):
    return re.findall(r"[A-Z][a-z]?", str(s))


def featurise(D):
    """Features from the released metadata alone: the adsorbate's composition,
    the bulk's composition, the surface's Miller indices, and the placement.
    No graph network and no relaxation."""
    ads_el = sorted({e for s in D.adsorbate.unique() for e in elements(s)})
    bulk_el = sorted({e for s in D.bulk_formula.dropna().unique()
                      for e in elements(s)})
    X = pd.DataFrame(index=D.index)
    for e in ads_el:
        X[f"ads_{e}"] = D.adsorbate.map(lambda s, e=e: elements(s).count(e))
    X["ads_natoms"] = D.adsorbate.map(lambda s: len(elements(s)))
    for e in bulk_el:
        X[f"bulk_{e}"] = D.bulk_formula.fillna("").map(
            lambda s, e=e: elements(s).count(e))
    X["bulk_nel"] = D.bulk_formula.fillna("").map(lambda s: len(set(elements(s))))
    for c in ("h", "k", "l", "shift", "heuristic", "site_x", "site_y", "site_z"):
        X[c] = D[c].to_numpy()
    X["top"] = D.top.astype(int).to_numpy()
    X["miller_sum"] = D[["h", "k", "l"]].abs().sum(axis=1).to_numpy()
    X["n_placements"] = D.groupby("system_id").system_id.transform("size").to_numpy()
    return X.fillna(0.0)


def main():
    import materials as M     # the decomposition and screening functions
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=os.path.join(
        os.environ.get("CS_WORKDIR", "."), ".cache", "oc20"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print(f"self-check passed (identity residual {M.self_check():.1e})")
    D = load_oc20(a.cache)
    D = add_bulk_composition(D, a.cache)
    print(f"OC20-Dense: {len(D)} converged relaxations, "
          f"{D.system_id.nunique()} adsorbate+surface systems, "
          f"{D.adsorbate.nunique()} adsorbates")
    print(f"  placements per system: median "
          f"{D.groupby('system_id').size().median():.0f}")
    print(f"  bulk formula resolved for {D.bulk_formula.notna().mean():.4f} "
          f"of rows")
    pv = D.groupby("system_id").success.mean()
    print(f"  within {SUCCESS_TOL} eV of the system minimum: "
          f"{D.success.mean():.4f} overall, per-system "
          f"{pv.min():.3f} to {pv.max():.3f} (median {pv.median():.3f})")

    X = featurise(D)
    y = D.success.to_numpy()
    groups = D.system_id.to_numpy()
    print(f"  {X.shape[1]} features from the released metadata")

    # folds hold whole systems, so a test fold's systems keep all their
    # placements and a within-system decision is still measurable
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold = np.empty(len(D), dtype=int)
    for i, (_, te) in enumerate(gkf.split(X, y, groups)):
        fold[te] = i
    D["fold"] = fold

    learners = {
        "Logistic": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "Random forest": lambda: RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=SEED),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(
            random_state=SEED),
    }

    score = {k: np.full(len(D), np.nan) for k in learners}
    for f in range(N_FOLDS):
        tr, te = fold != f, fold == f
        for name, make in learners.items():
            mdl = make()
            mdl.fit(X[tr], y[tr])
            score[name][te] = mdl.predict_proba(X[te])[:, 1]
        print(f"  fold {f}: trained on {int(tr.sum())} placements "
              f"({D.system_id[tr].nunique()} systems), tested on "
              f"{int(te.sum())} ({D.system_id[te].nunique()} systems)")

    # the chemistry-free reference: each system's expected success rate taken
    # from the OTHER systems that share its adsorbate, so it uses no label of
    # the system it scores and is constant within a system by construction
    prior = np.full(len(D), np.nan)
    for f in range(N_FOLDS):
        tr, te = fold != f, fold == f
        rate = D.loc[tr].groupby("adsorbate").success.mean()
        glob = float(D.loc[tr].success.mean())
        prior[te] = D.loc[te, "adsorbate"].map(rate).fillna(glob).to_numpy()
    score["Adsorbate prior"] = prior
    assert not np.isnan(prior).any()
    # it must be constant inside every system
    v = pd.DataFrame({"g": groups, "p": prior}).groupby("g").p.nunique()
    assert int(v.max()) == 1, f"prior varies inside {int((v > 1).sum())} systems"
    print("  the adsorbate prior is constant within every system")

    rows, scr = [], []
    for name, s in score.items():
        kind = "prior" if name == "Adsorbate prior" else "model"
        p, wi, be, w = M.decompose(y, s, groups)
        pa, wa, ba, war = M.decompose(y, s, D.adsorbate.to_numpy())
        rows.append(dict(model=name, kind=kind, pooled=p, within=wi,
                         between=be, w=w, pooled_ads=pa, within_ads=wa,
                         w_ads=war))
        for b in BUDGETS:
            found, n_scr = M.screen(y, s, groups, b,
                                    np.random.default_rng(200 + b))
            scr.append(dict(model=name, kind=kind, budget=b, found=found,
                            n_screens=n_scr))
        # and per fold, as the unit of the paired comparisons
        for f in range(N_FOLDS):
            m = fold == f
            pf, wf, bf, wwf = M.decompose(y[m], s[m], groups[m])
            ff, nf = M.screen(y[m], s[m], groups[m], HEADLINE_BUDGET,
                              np.random.default_rng(300 + f))
            rows.append(dict(model=name, kind=kind, fold=f, pooled=pf,
                             within=wf, between=bf, w=wwf, found=ff,
                             n_screens=nf))

    R = pd.DataFrame(rows)
    S = pd.DataFrame(scr)
    R.to_csv(f"{a.out}/catalysis_decomposition.csv", index=False)
    S.to_csv(f"{a.out}/catalysis_screening.csv", index=False)

    full = R[R.fold.isna()] if "fold" in R else R
    ok = full.within.notna() & full.between.notna()
    res = (full.w * full.within + (1 - full.w) * full.between
           - full.pooled)[ok].abs().max()
    print(f"\nidentity closes on all {int(ok.sum())} cells to {res:.1e}")
    assert res < 1e-9
    pw = float(full[full.kind == "prior"].within.iloc[0])
    assert abs(pw - 0.5) < 1e-12, pw
    print("the adsorbate prior scores exactly 0.500 within a system")

    T = (full.set_index("model")[["pooled", "within", "between", "w", "kind"]]
         .join(S[S.budget == HEADLINE_BUDGET].set_index("model")
               [["found", "n_screens"]]))
    T = T.sort_values("pooled", ascending=False)
    T.to_csv(f"{a.out}/catalysis_summary.csv")

    print(f"\nw, group = system   : {full[full.kind=='model'].w.mean():.6f}")
    print(f"w, group = adsorbate: {full[full.kind=='model'].w_ads.mean():.6f}")
    print(f"eligible screens: {int(T.n_screens.iloc[0])}")
    print(f"\n{'predictor':22s} {'pooled':>8s} {'within':>8s} {'between':>8s} "
          f"{'found@10':>9s}")
    for n, r in T.iterrows():
        tag = "  <- chemistry-free" if r["kind"] == "prior" else ""
        print(f"{n[:21]:22s} {r['pooled']:8.4f} {r['within']:8.4f} "
              f"{r['between']:8.4f} {r['found']:9.3f}{tag}")

    # does the pooled ordering disagree with the decision?
    import itertools
    names = list(T.index)
    for col in ("within", "found"):
        inv = [(i, j) for i, j in itertools.combinations(names, 2)
               if (T.loc[i, "pooled"] - T.loc[j, "pooled"]) *
                  (T.loc[i, col] - T.loc[j, col]) < 0]
        print(f"\npairs ordered oppositely by pooled and {col}: "
              f"{len(inv)} of {len(names)*(len(names)-1)//2}")
        for i, j in inv:
            print(f"    {i} vs {j}: pooled "
                  f"{T.loc[i,'pooled']-T.loc[j,'pooled']:+.4f}, "
                  f"{col} {T.loc[i,col]-T.loc[j,col]:+.4f}")

    # cluster bootstrap over systems for the headline differences
    print(f"\ncluster bootstrap over systems, {N_BOOT} resamples")
    uniq, code = np.unique(groups, return_inverse=True)
    idx_by = [np.where(code == i)[0] for i in range(len(uniq))]
    rb = np.random.default_rng(42)
    keys = list(score)
    acc = {k: {"pooled": [], "within": [], "found": []} for k in keys}
    for _ in range(N_BOOT):
        pick = rb.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by[i] for i in pick])
        rep = np.concatenate([np.full(len(idx_by[i]), r)
                              for r, i in enumerate(pick)])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for k in keys:
            sb = score[k][idx]
            p, wi, be, w = M.decompose(yb, sb, rep)
            f_, _ = M.screen(yb, sb, rep, HEADLINE_BUDGET,
                             np.random.default_rng(5), draws=3)
            acc[k]["pooled"].append(p)
            acc[k]["within"].append(wi)
            acc[k]["found"].append(f_)
    B = []
    for k in keys:
        for q in ("pooled", "within", "found"):
            v = np.array(acc[k][q], float)
            v = v[~np.isnan(v)]
            B.append(dict(model=k, quantity=q, mean=float(v.mean()),
                          lo=float(np.percentile(v, 2.5)),
                          hi=float(np.percentile(v, 97.5)), n=len(v)))
    BD = pd.DataFrame(B)
    BD.to_csv(f"{a.out}/catalysis_bootstrap.csv", index=False)
    print(BD.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # paired: each learner minus the adsorbate prior, on the same resamples
    # (every key was appended on the same replicates, so the lists align)
    pri = [k for k in keys if T.loc[k, "kind"] == "prior"][0]
    G = []
    for k in keys:
        if k == pri:
            continue
        row = dict(model=k, reference=pri)
        for q in ("pooled", "within", "found"):
            d = np.array(acc[k][q], float) - np.array(acc[pri][q], float)
            row.update({f"d_{q}": float(T.loc[k, q] - T.loc[pri, q]),
                        f"{q}_lo": float(np.percentile(d, 2.5)),
                        f"{q}_hi": float(np.percentile(d, 97.5))})
        row["point_ratio_pooled_over_within"] = row["d_pooled"] / row["d_within"]
        G.append(row)
    GD = pd.DataFrame(G)
    GD.to_csv(f"{a.out}/catalysis_gain_vs_prior.csv", index=False)
    print(GD.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    json.dump(dict(n_relaxations=int(len(D)), n_systems=int(D.system_id.nunique()),
                   n_adsorbates=int(D.adsorbate.nunique()),
                   success_tol_eV=SUCCESS_TOL),
              open(f"{a.out}/catalysis_meta.json", "w"), indent=1)
    print(f"\nwrote catalysis_decomposition.csv, _screening.csv, _summary.csv, "
          f"_bootstrap.csv")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
