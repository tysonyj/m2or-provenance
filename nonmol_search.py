#!/usr/bin/env python3
"""Candidates 2 and 3 of the prespecified non-molecular inversion search.

Follows PRESPECIFICATION_nonmolecular.md (SHA-256 b26834db...) as amended by
PRESPECIFICATION_nonmolecular_AMENDMENT_1.md (SHA-256 a5b485fd...): the paper's
three untuned learners plus a group prior, two split rules, every measure
computed per test fold and averaged, and an inversion called resolved only when
a cluster bootstrap over groups excludes zero on both differences.

Candidate 2, NASA C-MAPSS FD001-FD004 training sets (run to failure, so the
remaining useful life of every cycle is known): group = engine unit, candidate
= one flight-cycle snapshot, positive = remaining useful life of at most 30
cycles.  The prespecification's decision column reads "which engines to
inspect now", which does not match its own group and candidate columns; the
analysis follows the group, candidate and positive columns, and the mismatch is
reported rather than repaired.

Candidate 3, UCI SECOM: group = production day, candidate = one wafer test
record, positive = failed inspection.

Neither data set is redistributed.  C-MAPSS is NASA's, taken from a CC-BY-4.0
Zenodo record that bundles the original file set (doi:10.5281/zenodo.23424958);
its integrity is checked against NASA's documented row and engine counts.
SECOM is UCI repository entry 179 (doi:10.24432/C54305).

Usage:  python3 nonmol_search.py --out results
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

RUL_POSITIVE = 30
N_FOLDS = 5
SEED = 0
BUDGET = 10
N_BOOT = 1000
CMAPSS_URL = "https://zenodo.org/records/23424958/files/CMAPSSData.zip?download=1"
CMAPSS_MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
CMAPSS_DOC = {"FD001": (20631, 100), "FD002": (53759, 260),
              "FD003": (24720, 100), "FD004": (61249, 249)}
SECOM_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"


def _get(url, dest):
    if not os.path.exists(dest):
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as fh:
            fh.write(r.read())
    return dest


def load_cmapss(cache):
    import hashlib
    p = _get(CMAPSS_URL, os.path.join(cache, "CMAPSSData.zip"))
    assert hashlib.md5(open(p, "rb").read()).hexdigest() == CMAPSS_MD5
    z = zipfile.ZipFile(p)
    parts = []
    for fd, (nrow, neng) in CMAPSS_DOC.items():
        nm = [n for n in z.namelist() if n.endswith(f"train_{fd}.txt")][0]
        d = pd.read_csv(io.BytesIO(z.read(nm)), sep=r"\s+", header=None)
        assert len(d) == nrow and d[0].nunique() == neng, fd
        d.columns = (["unit", "cycle", "op1", "op2", "op3"]
                     + [f"s{i}" for i in range(1, 22)])
        d["subset"] = fd
        d["group"] = fd + "-" + d.unit.astype(str)
        d["rul"] = d.groupby("unit").cycle.transform("max") - d.cycle
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    D["y"] = (D.rul <= RUL_POSITIVE).astype(int)
    feats = ["cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    return D, feats, "subset"


def load_secom(cache):
    p = _get(SECOM_URL, os.path.join(cache, "secom.zip"))
    z = zipfile.ZipFile(p)
    X = pd.read_csv(io.BytesIO(z.read("secom.data")), sep=" ", header=None)
    L = pd.read_csv(io.BytesIO(z.read("secom_labels.data")), sep=" ",
                    header=None, names=["label", "ts"])
    assert X.shape == (1567, 590) and int((L.label == 1).sum()) == 104
    ts = pd.to_datetime(L.ts.str.strip('"'), dayfirst=True)
    X.columns = [f"f{i}" for i in range(X.shape[1])]
    D = X.copy()
    D["y"] = (L.label == 1).astype(int).to_numpy()
    D["group"] = ts.dt.strftime("%Y-%m-%d").to_numpy()
    # the coarser level the group-disjoint prior falls back to
    D["week"] = ts.dt.strftime("%G-W%V").to_numpy()
    return D, list(X.columns), "week"


def learners():
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # median imputation, fitted on the training part only, for every learner
    return {
        "Logistic": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=5000, random_state=SEED)),
        "Random forest": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)),
        "Gradient boosting": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(random_state=SEED)),
    }


def fit_scores(D, feats, coarse, split):
    from sklearn.model_selection import GroupKFold, KFold
    X = D[feats].to_numpy(dtype=float)
    y = D.y.to_numpy()
    g = D.group.to_numpy()
    fold = np.empty(len(D), dtype=int)
    it = (GroupKFold(N_FOLDS).split(X, y, g) if split == "group-disjoint"
          else KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X))
    for i, (_, te) in enumerate(it):
        fold[te] = i
    L = learners()
    S = {k: np.full(len(D), np.nan) for k in list(L) + ["Group prior"]}
    for f in range(N_FOLDS):
        tr, te = fold != f, fold == f
        for name, make in L.items():
            m = make()
            m.fit(X[tr], y[tr])
            S[name][te] = m.predict_proba(X[te])[:, 1]
        glob = float(y[tr].mean())
        crate = D.loc[tr].groupby(coarse).y.mean()
        if split == "group-seen":
            grate = D.loc[tr].groupby("group").y.mean()
            v = D.loc[te, "group"].map(grate).fillna(D.loc[te, coarse].map(crate))
        else:
            v = D.loc[te, coarse].map(crate)
        S["Group prior"][te] = v.fillna(glob).to_numpy()
    return S, fold, y, g


def per_fold(S, fold, y, g, idx=None, rep=None, draws=20, seed0=0):
    import materials as M
    if idx is None:
        idx = np.arange(len(y))
        rep = g
    out = {k: dict(pooled=[], within=[], between=[], w=[], found=[], n_scr=[])
           for k in S}
    for f in range(N_FOLDS):
        m = fold[idx] == f
        yy, gg = y[idx][m], rep[m]
        if len(yy) == 0 or yy.min() == yy.max():
            continue
        for k in S:
            s = S[k][idx][m]
            p, wi, be, w = M.decompose(yy, s, gg)
            fd, ns = M.screen(yy, s, gg, BUDGET, np.random.default_rng(seed0 + f),
                              draws=draws)
            for key, val in (("pooled", p), ("within", wi), ("between", be),
                             ("w", w), ("found", fd), ("n_scr", ns)):
                out[k][key].append(val)
    return {k: {q: (float(np.nanmean(v)) if len(v) and not
                    np.all(np.isnan(np.asarray(v, float))) else float("nan"))
                for q, v in d.items()} for k, d in out.items()}


def analyse(name, D, feats, coarse, out_dir):
    import materials as M
    results = {}
    for split in ("group-disjoint", "group-seen"):
        S, fold, y, g = fit_scores(D, feats, coarse, split)
        # Amendment 1: the prior must be single-valued inside a group, per fold
        for f in range(N_FOLDS):
            m = fold == f
            nv = pd.DataFrame({"g": g[m], "p": S["Group prior"][m]}
                              ).groupby("g").p.nunique().max()
            assert nv == 1, (split, f, nv)
        T = pd.DataFrame(per_fold(S, fold, y, g)).T
        T = T.sort_values("pooled", ascending=False)
        pw = T.loc["Group prior", "within"]
        assert np.isnan(pw) or abs(pw - 0.5) < 1e-12, pw
        print(f"\n[{name}, {split}]  w {T.w.mean():.5f}, "
              f"screens per fold {T.n_scr.mean():.1f}")
        print(f"  {'predictor':18s} {'pooled':>8s} {'within':>8s} "
              f"{'between':>8s} {'pos/10':>8s}")
        for n, r in T.iterrows():
            print(f"  {n:18s} {r['pooled']:8.4f} {r['within']:8.4f} "
                  f"{r['between']:8.4f} {r['found']:8.3f}")
        screen_ok = T.n_scr.mean() >= 1
        top_inv = (screen_ok and T.found.notna().all()
                   and T.index[0] != T.found.idxmax())
        pairs = []
        if screen_ok:
            for a, b in itertools.combinations(T.index, 2):
                dp = T.loc[a, "pooled"] - T.loc[b, "pooled"]
                dfd = T.loc[a, "found"] - T.loc[b, "found"]
                if dp * dfd < 0:
                    pairs.append((a, b))
        print(f"  top-rank inversion: "
              f"{'not measurable (no eligible screens)' if not screen_ok else ('YES' if top_inv else 'no')}")
        print(f"  pairwise inversions: "
              f"{'not measurable' if not screen_ok else len(pairs)}")

        boots = []
        if pairs or top_inv:
            uniq, code = np.unique(g, return_inverse=True)
            idx_by = [np.where(code == i)[0] for i in range(len(uniq))]
            todo = list(pairs)
            if top_inv:
                todo.append((T.index[0], T.found.idxmax()))
            todo = list(dict.fromkeys(todo))
            acc = {pr: ([], []) for pr in todo}
            rb = np.random.default_rng(2026)
            for _ in range(N_BOOT):
                pick = rb.integers(0, len(uniq), len(uniq))
                idx = np.concatenate([idx_by[i] for i in pick])
                rep = np.concatenate([np.full(len(idx_by[i]), r)
                                      for r, i in enumerate(pick)])
                r = per_fold(S, fold, y, g, idx, rep, draws=5)
                for a, b in todo:
                    acc[(a, b)][0].append(r[a]["pooled"] - r[b]["pooled"])
                    acc[(a, b)][1].append(r[a]["found"] - r[b]["found"])
            for (a, b), (dp, dfd) in acc.items():
                dp, dfd = np.array(dp), np.array(dfd)
                lp, hp = np.nanpercentile(dp, [2.5, 97.5])
                lf, hf = np.nanpercentile(dfd, [2.5, 97.5])
                # the difference is the one between the point estimates, which
                # is what selected the pair; the bootstrap gives its interval,
                # and its mean is kept beside it.  Where a screen has very few
                # eligible candidates the two can differ in sign, and the
                # released table shows both.
                pp = float(T.loc[a, "pooled"] - T.loc[b, "pooled"])
                pf = float(T.loc[a, "found"] - T.loc[b, "found"])
                resolved = (lp * hp > 0) and (lf * hf > 0) and \
                    np.sign(pp) != np.sign(pf)
                print(f"    {a} vs {b}: pooled {pp:+.4f} "
                      f"[{lp:+.4f}, {hp:+.4f}], pos/10 {pf:+.3f} "
                      f"[{lf:+.3f}, {hf:+.3f}]  "
                      f"{'RESOLVED' if resolved else 'near-tie, not an inversion'}")
                boots.append(dict(candidate=name, split=split, a=a, b=b,
                                  d_pooled=pp, pooled_lo=lp,
                                  pooled_hi=hp, d_found=pf,
                                  found_lo=lf, found_hi=hf, resolved=bool(resolved),
                                  boot_mean_pooled=float(np.nanmean(dp)),
                                  boot_mean_found=float(np.nanmean(dfd))))
        T.insert(0, "split", split)
        T.insert(0, "candidate", name)
        results[split] = (T, boots)
    return results


def main():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import materials as M
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=os.path.join(
        os.environ.get("CS_WORKDIR", "."), ".cache", "nonmol"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    print(f"self-check passed (identity residual {M.self_check():.1e})")

    tables, boots = [], []
    for name, loader in (("C-MAPSS", load_cmapss), ("SECOM", load_secom)):
        D, feats, coarse = loader(a.cache)
        gs = D.groupby("group").y.agg(["size", "mean"])
        print(f"\n=== {name}: {len(D)} records, {len(gs)} groups, "
              f"positive rate {D.y.mean():.4f}, per-group "
              f"{gs['mean'].min():.3f} to {gs['mean'].max():.3f}, "
              f"{len(feats)} features ===")
        for split, (T, b) in analyse(name, D, feats, coarse, a.out).items():
            tables.append(T.reset_index().rename(columns={"index": "predictor"}))
            boots.extend(b)
    pd.concat(tables).to_csv(f"{a.out}/nonmol_search_summary.csv", index=False)
    pd.DataFrame(boots).to_csv(f"{a.out}/nonmol_search_inversions.csv", index=False)
    print(f"\nwrote {a.out}/nonmol_search_summary.csv and _inversions.csv")


if __name__ == "__main__":
    main()
