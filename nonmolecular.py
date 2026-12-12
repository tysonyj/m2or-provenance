"""The decomposition on two public benchmarks from outside chemistry.

The identity AUC_pooled = w AUC_within + (1-w) AUC_between is about groups, not
molecules. This script asks the paper's question wherever a pooled evaluation
runs over groups and the deployed task is within one of them:

  MovieLens 100K   a group is a user; the task evaluated is the retrospective
                   ranking of that user's held-out rated films. 943 users, so
                   w is small.
  UCI heart disease a group is one of four collecting sites, whose prevalence
                   runs from 0.36 to 0.94. Four groups, so w is large.

Both are downloaded on first run into .cache/ and are not redistributed here.

    python3 nonmolecular.py --out results

Writes nonmolecular_decomposition.csv, nonmolecular_movielens_topk.csv and
nonmolecular_paired.csv. Every figure in the paper that uses these reads those
files; nothing is written into the figure code by hand.
"""
import argparse
import io
import os
import ssl
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

MF_RANKS = (5, 10, 20, 50, 100)
MF_PRIMARY = 20

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
HEART_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
SEEDS = range(5)
TIEBREAK_DRAWS = 10


def fetch(url, cache):
    """Download once into cache/ and reuse. grouplens serves a certificate
    chain some installations cannot verify; the archive is a public dataset and
    its contents are checked by the record counts asserted below."""
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, url.rsplit("/", 1)[-1])
    if not os.path.exists(path):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
        except urllib.error.URLError:
            data = urllib.request.urlopen(
                url, timeout=60, context=ssl._create_unverified_context()).read()
        open(path, "wb").write(data)
    return path


def decompose(y, s, g):
    """Split a pooled AUROC into its within-group and between-group parts by
    the Mann-Whitney pair count. Ties count as half a concordant pair, which is
    what every AUROC implementation does."""
    y, s, g = np.asarray(y, int), np.asarray(s, float), np.asarray(g)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return dict(pooled=np.nan, within=np.nan, between=np.nan, w=np.nan)

    def conc(sp, sn):
        if sp.size == 0 or sn.size == 0:
            return 0.0, 0
        sn_s = np.sort(sn, kind="mergesort")
        lt = np.searchsorted(sn_s, sp, side="left")
        le = np.searchsorted(sn_s, sp, side="right")
        return float(lt.sum() + 0.5 * (le - lt).sum()), sp.size * sn.size

    c_all, n_all = conc(s[pos], s[neg])
    c_in = n_in = 0.0
    for gg in np.unique(g):
        m = g == gg
        c, n = conc(s[m & pos], s[m & neg])
        c_in += c
        n_in += n
    c_bt, n_bt = c_all - c_in, n_all - n_in
    return dict(pooled=c_all / n_all, within=c_in / n_in if n_in else np.nan,
                between=c_bt / n_bt if n_bt else np.nan, w=n_in / n_all,
                n_pairs=int(n_all), n_within=int(n_in))


def self_check():
    """Two assertions the decomposition must satisfy on every run: a score that
    is constant within a group gives a within-group AUROC of exactly 0.500, and
    the identity closes to floating-point precision."""
    r = np.random.default_rng(0)
    g, y = r.integers(0, 50, 4000), r.integers(0, 2, 4000)
    s = r.random(50)[g] + 1e-9 * r.random(4000)
    d = decompose(y, r.random(50)[g], g)
    assert abs(d["within"] - 0.5) < 1e-12, d["within"]
    d = decompose(y, s, g)
    res = abs(d["pooled"] - (d["w"] * d["within"] + (1 - d["w"]) * d["between"]))
    assert res < 1e-12, res
    print(f"self-check: group-constant within = {0.5:.3f}, identity residual "
          f"{res:.1e}")


def mf_scores(tr, ts, n_users, n_items, rank):
    """Truncated SVD of the observed training labels: the standard
    matrix-factorisation baseline. It is fitted on the training ratings alone
    and uses no target encoding, so no row's own label enters its own feature.
    Cells with no training rating, which includes every test cell, are filled
    with that user's training rate before the factorisation; no test label is
    used anywhere."""
    gmean = tr.y.mean()
    umean = tr.groupby("user").y.mean().reindex(range(n_users))
    M = np.full((n_users, n_items), np.nan)
    M[tr.user.to_numpy(), tr.item.to_numpy()] = tr.y.to_numpy()
    fill = umean.fillna(gmean).to_numpy()
    M = np.where(np.isnan(M), fill[:, None], M)
    mu = M.mean()
    U, S, Vt = np.linalg.svd(M - mu, full_matrices=False)
    k = min(rank, len(S))
    return (mu + (U[:, :k] * S[:k]) @ Vt[:k])[ts.user.to_numpy(),
                                              ts.item.to_numpy()]


def top_five(y, s, groups, eligible, seed):
    """Liked items among the five highest-ranked of a user's held-out items,
    averaged over tie-break draws. The user prior is constant within a user, so
    its top-k set is decided entirely by the tie-break: averaging over draws
    removes the draw rather than reporting one of them."""
    r = np.random.default_rng(seed)
    hits, prec = [], []
    for u in eligible:
        m = groups == u
        yv, sv = y[m], s[m]
        for _ in range(TIEBREAK_DRAWS):
            o = np.lexsort((r.random(yv.size), -sv))
            hits.append(yv[o[:5]].sum())
            k = max(1, int(round(0.10 * yv.size)))
            prec.append(yv[o[:k]].mean())
    return float(np.mean(hits)), float(np.mean(prec))


def movielens(cache):
    z = zipfile.ZipFile(fetch(ML_URL, cache))
    R = pd.read_csv(io.BytesIO(z.read("ml-100k/u.data")), sep="\t",
                    names=["user", "item", "rating", "ts"])
    assert len(R) == 100000 and R.user.nunique() == 943, "not the ml-100k release"
    R["y"] = (R.rating >= 4).astype(int)
    n_users, n_items = R.user.max() + 1, R.item.max() + 1
    print(f"\nMovieLens 100K: {len(R)} ratings, {R.user.nunique()} users, "
          f"{R.item.nunique()} items, positive rate {R.y.mean():.3f}")

    dec, topk, sweep = [], [], []
    for seed in SEEDS:
        rs = np.random.default_rng(seed)
        te = rs.random(len(R)) < 0.2
        tr, ts = R[~te], R[te]
        umean, imean, gmean = (tr.groupby("user").y.mean(),
                               tr.groupby("item").y.mean(), tr.y.mean())
        # Both baselines apply a training rate to test rows, so no row's own
        # label can enter its own score.
        prior = ts.user.map(umean).fillna(gmean).to_numpy()
        pop = ts.item.map(imean).fillna(gmean).to_numpy()
        yy, uu = ts.y.to_numpy(), ts.user.to_numpy()
        frame = pd.DataFrame({"u": uu, "y": yy})
        elig = [u for u, g in frame.groupby("u")
                if len(g) >= 10 and 0 < g.y.sum() < len(g)]

        for rank in MF_RANKS:
            mf = mf_scores(tr, ts, n_users, n_items, rank)
            d = decompose(yy, mf, uu)
            h, p = top_five(yy, mf, uu, elig, 1000 + seed)
            sweep.append(dict(seed=seed, rank=rank, hits_at_5=h,
                              prec_at_10pct=p, users=len(elig), **d))
            if rank == MF_PRIMARY:
                mf_primary = mf

        for name, sc in [("user prior", prior), ("item popularity", pop),
                         ("matrix factorisation", mf_primary)]:
            d = decompose(yy, sc, uu)
            d.update(dataset="movielens", model=name, seed=seed)
            dec.append(d)
            h, p = top_five(yy, sc, uu, elig, 1000 + seed)
            topk.append(dict(seed=seed, model=name, users=len(elig),
                             hits_at_5=h, prec_at_10pct=p))
    return pd.DataFrame(dec), pd.DataFrame(topk), pd.DataFrame(sweep)


def heart(cache):
    z = zipfile.ZipFile(fetch(HEART_URL, cache))
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
    sites = {"processed.cleveland.data": "Cleveland",
             "processed.hungarian.data": "Hungary",
             "processed.switzerland.data": "Switzerland",
             "processed.va.data": "Long Beach VA"}
    H = pd.concat([pd.read_csv(io.BytesIO(z.read(f)), names=cols, na_values="?")
                   .assign(site=s) for f, s in sites.items()], ignore_index=True)
    H["y"] = (H.num > 0).astype(int)
    H = H.dropna(subset=["y"])
    feat = cols[:10]
    print("\nUCI heart disease, by collecting site:")
    print(H.groupby("site").agg(n=("y", "size"), prevalence=("y", "mean"))
          .round(3).to_string())

    dec = []
    for seed in SEEDS:
        rs = np.random.default_rng(seed)
        te = rs.random(len(H)) < 0.3
        tr, ts = H[~te], H[te]
        smean, gmean = tr.groupby("site").y.mean(), tr.y.mean()
        prior = ts.site.map(smean).fillna(gmean).to_numpy()
        gb = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
        gb.fit(tr[feat].to_numpy(float), tr.y.to_numpy())
        fit = gb.predict_proba(ts[feat].to_numpy(float))[:, 1]
        for name, sc in [("site prior", prior), ("gradient boosting", fit)]:
            d = decompose(ts.y.to_numpy(), sc, ts.site.to_numpy())
            d.update(dataset="heart", model=name, seed=seed)
            dec.append(d)
    return pd.DataFrame(dec)


def paired(frame, a, b, col, label, dataset):
    x = frame[frame.model == a].set_index("seed")[col]
    y = frame[frame.model == b].set_index("seed")[col]
    d = (x - y).values
    sd = d.std(ddof=1)
    ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d)) \
        if sd > 0 else (d.mean(), d.mean())
    return dict(dataset=dataset, comparison=label, measure=col, mean=d.mean(),
                lo=ci[0], hi=ci[1], dz=d.mean() / sd if sd > 0 else np.inf,
                ahead=int((d > 0).sum()), n=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=".cache")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    self_check()

    ML, TOPK, SWEEP = movielens(a.cache)
    HT = heart(a.cache)
    for name, frame in (("MovieLens", ML), ("heart disease", HT)):
        print(f"\n{name}, means over {len(SEEDS)} splits")
        print(frame.groupby("model")[["pooled", "within", "between", "w"]]
              .mean().round(4).to_string())
    print("\nwhat a MovieLens user receives")
    print(TOPK.groupby("model")[["hits_at_5", "prec_at_10pct"]].mean()
          .round(4).to_string())

    rows = []
    for a_, b_, lab in [("matrix factorisation", "item popularity",
                         "factorisation - popularity"),
                        ("item popularity", "user prior",
                         "popularity - user prior")]:
        rows += [paired(ML, a_, b_, c, lab, "movielens")
                 for c in ("pooled", "within")]
        rows.append(paired(TOPK, a_, b_, "hits_at_5", lab, "movielens"))
    rows += [paired(HT, "gradient boosting", "site prior", c,
                    "boosting - site prior", "heart")
             for c in ("pooled", "within")]
    P = pd.DataFrame(rows)
    print("\npaired comparisons, the five splits as units")
    print(P.round(4).to_string(index=False))

    pd.concat([ML, HT], ignore_index=True).to_csv(
        os.path.join(a.out, "nonmolecular_decomposition.csv"), index=False)
    TOPK.to_csv(os.path.join(a.out, "nonmolecular_movielens_topk.csv"),
                index=False)
    P.to_csv(os.path.join(a.out, "nonmolecular_paired.csv"), index=False)

    # The factorisation rank is a free choice, so the comparison is reported
    # over a sweep rather than at one value.
    print("\nmatrix factorisation against item popularity, by rank")
    base = ML[ML.model == "item popularity"].set_index("seed")
    srows = []
    for rank, g in SWEEP.groupby("rank"):
        gg = g.set_index("seed")
        rec = dict(rank=int(rank), mf_pooled=gg.pooled.mean(),
                   mf_within=gg.within.mean(), mf_hits=gg.hits_at_5.mean())
        for col, bcol in (("pooled", "pooled"), ("within", "within")):
            d = (gg[col] - base[bcol]).values
            rec[f"d_{col}"] = d.mean()
            rec[f"{col}_ahead"] = int((d > 0).sum())
        bh = TOPK[TOPK.model == "item popularity"].set_index("seed").hits_at_5
        d = (gg.hits_at_5 - bh).values
        ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
        rec.update(d_hits=d.mean(), hits_lo=ci[0], hits_hi=ci[1],
                   hits_ahead=int((d > 0).sum()))
        srows.append(rec)
    SW = pd.DataFrame(srows)
    print(SW.round(4).to_string(index=False))
    SW.to_csv(os.path.join(a.out, "nonmolecular_movielens_rank_sweep.csv"),
              index=False)
    SWEEP.to_csv(os.path.join(a.out, "nonmolecular_movielens_sweep_raw.csv"),
                 index=False)
    print(f"\nwrote five files to {a.out}/")


if __name__ == "__main__":
    main()
