#!/usr/bin/env python3
"""The six main-text figures of the Nature Communications version.

Each panel is drawn from a released result table and prints the numbers it
draws, so that every figure value can be read against the text without opening
the figure. Nothing here fits a model; the tables are the record.

    python nc_figures.py --res results --out ms

Fig 1  the identity, the weight, and what the weight is across panels
Fig 2  the empirical decomposition, and how much of it is receptor-specific
Fig 3  the screening consequence and its robustness checks
Fig 4  the cost of selecting on the pooled metric, nested
Fig 5  what leaves the screen untouched and what moves the pooled number
Fig 6  the third panel and the three predictions fixed before it existed
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

FIGW = 7.09                      # 180 mm, Nature's two-column width
# a tight-cropped save adds its margin text to the canvas, so a figure saved
# that way starts narrower and still lands on the page width
FIGW_TIGHT = FIGW - 0.12
DBLUE, LBLUE, RED, GREY, GREEN = ("#1f4e79", "#6fa8dc", "#cc4125",
                                  "#7f7f7f", "#4a7c3f")
MODELS = ["ReceptorPrior", "Logistic", "HistGB", "RandomForest"]
SHORT = {"ReceptorPrior": "Target\nprior", "Logistic": "Logistic",
         "HistGB": "Gradient\nboosting", "RandomForest": "Random\nforest"}
COLOR = {"ReceptorPrior": RED, "Logistic": LBLUE, "HistGB": DBLUE,
         "RandomForest": GREY}
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.linewidth": 0.8, "font.family": "DejaVu Sans"})


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, width=0.8)


def letter(ax, c, dx=None, dy=None):
    """Register a panel letter; the position is set once, at save time.

    Placing the letter in axes fractions puts it a different distance from the
    axis on every panel, because the panels differ in width and in how wide
    their tick labels are. The letters are therefore recorded here and placed
    by place_letters below, at one fixed offset in points from the left edge of
    each panel's y-axis decorations, so every letter sits in the same place.
    """
    ax.figure._letters = getattr(ax.figure, "_letters", []) + [(ax, c)]


def place_letters(fig, gap_pt=5.0, rise_pt=1.0, size=10):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    gx = gap_pt / 72.0 / fig.get_figwidth()
    gy = rise_pt / 72.0 / fig.get_figheight()
    for ax, c in getattr(fig, "_letters", []):
        pos = ax.get_position()
        x0 = pos.x0
        bb = ax.yaxis.get_tightbbox(r)
        if bb is not None and bb.width > 1.0:
            x0 = min(x0, inv.transform((bb.x0, 0.0))[0])
        fig.text(x0 - gx, pos.y1 + gy, c, fontsize=size, fontweight="bold",
                 va="bottom", ha="left")


def fit_texts(ax, pad_pt=2.0):
    """Widen the data limits until every annotation drawn in them fits inside.

    Several panels label their points, and a label that sticks out is clipped
    by the axes rather than drawn over the margin. Calling margins() does not
    help once set_xlim has turned autoscaling off, so the overflow is measured
    after a draw and the limits are moved by exactly that much.
    """
    fig = ax.figure
    for _ in range(4):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        ab = ax.get_window_extent(r)
        over = [0.0, 0.0, 0.0, 0.0]                      # l, r, b, t in pixels
        for t in ax.texts:
            if not t.get_visible():
                continue
            bb = t.get_window_extent(r)
            over[0] = max(over[0], ab.x0 - bb.x0)
            over[1] = max(over[1], bb.x1 - ab.x1)
            over[2] = max(over[2], ab.y0 - bb.y0)
            over[3] = max(over[3], bb.y1 - ab.y1)
        if max(over) <= 0.0:
            return
        p = pad_pt * fig.dpi / 72.0
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        fx = (x1 - x0) / max(ab.width, 1.0)
        fy = (y1 - y0) / max(ab.height, 1.0)
        ax.set_xlim(x0 - (over[0] + p) * fx if over[0] > 0 else x0,
                    x1 + (over[1] + p) * fx if over[1] > 0 else x1)
        lo = y0 - (over[2] + p) * fy if over[2] > 0 else y0
        hi = y1 + (over[3] + p) * fy if over[3] > 0 else y1
        ax.set_ylim(lo, hi)


def shrink_to_fit(ann, ax, x0, x1, floor=5.2):
    """Reduce an in-bar label's size until it fits between two data x values."""
    fig = ax.figure
    for _ in range(40):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        room = abs(ax.transData.transform((x1, 0))[0]
                   - ax.transData.transform((x0, 0))[0])
        if ann.get_window_extent(r).width <= room or ann.get_fontsize() <= floor:
            return
        ann.set_fontsize(ann.get_fontsize() - 0.2)


def save(fig, out, name, bbox="tight"):
    """Write the figure twice: a 400 dpi raster and the vector original.

    The manuscript includes the PNG, which is what the layout checks read;
    the PDF is the editable line art a journal asks for at acceptance. Both
    come from one draw, so they cannot drift apart. Figure 1 carries a
    rasterised schematic inside its PDF, since that panel is an image: the
    vector save is given a dpi so that image is embedded at 600 ppi rather
    than at the backend default, which would put it below the journal's floor.
    """
    place_letters(fig)
    fig.savefig(os.path.join(out, name), dpi=400, bbox_inches=bbox)
    vec = os.path.join(out, os.path.splitext(name)[0] + ".pdf")
    fig.savefig(vec, dpi=600, bbox_inches=bbox)
    plt.close(fig)


SCREEN_METRICS = ["hits_at_budget", "precision_at_5", "ef_1", "ef_5", "ef_10"]


def by_fold(frame, metrics=None):
    """Aggregate per-receptor screening rows to the fold, then to the model.

    The fold is the statistical unit everywhere in this paper, and receptors
    within a fold are neither independent nor of comparable size, so a screen-
    weighted mean would let the folds with the most receptors set the result.
    This is the aggregation the released screening tables are summarised with
    and the one every screening number in the text uses; it is not the same as
    averaging over all receptor screens, and for enrichment at 5 per cent the
    two even order the learners differently.
    """
    mets = [m for m in (metrics or SCREEN_METRICS) if m in frame.columns]
    per_fold = frame.groupby(["model", "fold"])[mets].mean().reset_index()
    return per_fold.groupby("model")[mets].mean()


def scatter_models(ax, xs, ys, models, place, pad=0.20):
    """Plot one point per model, with the label placed where it has room.

    The points of these panels sit close together, so label positions are given
    explicitly per panel rather than derived: automatic placement put three
    labels on top of one another in the ChEMBL panel, where three models differ
    by less than 0.05 AUROC.
    """
    xv = np.array([xs[m] for m in models], dtype=float)
    yv = np.array([ys[m] for m in models], dtype=float)
    xr, yr = xv.max() - xv.min(), yv.max() - yv.min()
    ax.set_xlim(xv.min() - 1.3 * pad * xr, xv.max() + 1.3 * pad * xr)
    ax.set_ylim(yv.min() - 1.6 * pad * yr, yv.max() + 1.5 * pad * yr)
    for m, x, y in zip(models, xv, yv):
        ax.scatter([x], [y], s=52, color=COLOR[m], zorder=4,
                   edgecolor="white", linewidth=0.7)
        dx, dy, ha, va = place[m]
        ax.annotate(SHORT[m].replace("\n", " "), xy=(x, y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.6, ha=ha, va=va,
                    color=COLOR[m])


PLACE_M2OR = {"RandomForest": (7, 0, "left", "center"),
              "HistGB": (0, 9, "center", "bottom"),
              "Logistic": (7, 0, "left", "center"),
              "ReceptorPrior": (0, -10, "center", "top")}
PLACE_CHEMBL = {"ReceptorPrior": (8, 0, "left", "center"),
                "Logistic": (-7, 0, "right", "center"),
                "HistGB": (0, -10, "center", "top"),
                "RandomForest": (0, 9, "center", "bottom")}
PLACE_GPCR = {"ReceptorPrior": (8, 0, "left", "center"),
              "Logistic": (0, -10, "center", "top"),
              "HistGB": (-8, 1, "right", "bottom"),
              "RandomForest": (-7, 7, "right", "bottom")}


# ------------------------------------------------------------------- figure 1
def scheme_aspect(name):
    """Width over height of a supplied schematic, already trimmed."""
    img = plt.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "scheme_panels", name + ".png"))
    return img.shape[1] / float(img.shape[0])


def place_scheme(fig, name, width_in, figw, figh, head=0.17, tag="a"):
    """Place a supplied schematic across the top of a figure, as panel a.

    The artwork goes in as it is: centred, at its own aspect ratio, with a
    strip above it for the panel letter.  Returns the height it takes,
    letter included, in inches.
    """
    img = plt.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "scheme_panels", name + ".png"))
    h = width_in / (img.shape[1] / float(img.shape[0]))
    x = (figw - width_in) / 2.0
    y = figh - head - h
    S = fig.add_axes([x / figw, y / figh, width_in / figw, h / figh])
    S.imshow(img, interpolation="antialiased")
    S.set_axis_off()
    fig.text(0.012, (y + h + 0.02) / figh, tag, fontsize=10,
             fontweight="bold", va="bottom", ha="left")
    return head + h


def fig1(res, out):
    """The identity, the weight it turns on, and the weight across panels."""
    W = pd.read_csv(os.path.join(res, "within_receptor.csv"))
    M = W[W.task.isin(["T1", "T2", "T3"]) & W.model.notna()].copy()
    # A fold where every comparable pair falls inside one receptor (w = 1) has
    # no between-receptor term to check the identity against, and one where
    # none does (w = 0) has no within term; those rows are counted in the
    # caption rather than silently averaged in.
    n_all = len(M)
    M = M[(M.pairs_within + M.pairs_between > 0)
          & M.auc_within.notna() & M.auc_between.notna()].copy()
    print("\nF1   %d of %d fold-model rows have both terms defined"
          % (len(M), n_all))

    # Panels a to d are the schematic artwork supplied for this figure,
    # placed as images.  Each keeps its own aspect ratio and is centred in
    # its half of the row, so the four are laid out 2 by 2 above the measured
    # panels and the whole of Figure 1 stays one file.
    HERE = os.path.dirname(os.path.abspath(__file__))
    PANELS = [plt.imread(os.path.join(HERE, "scheme_panels", "t_%s.png" % c))
              for c in "abcd"]
    ASP = [p.shape[1] / p.shape[0] for p in PANELS]
    # The two schematic columns take the x-extent of the two data panels
    # below them, so the artwork lines up with the measured panels instead of
    # running past them; that also makes the schematics smaller.
    L, R, WSP, WR = 0.142, 0.978, 0.34, (1.12, 1.0)
    # The two schematic columns start where the ink of the data panel below
    # them starts -- that is, at the left of its tick labels, not of its axes
    # box -- and each row is drawn at one height, so the artwork lines up with
    # the measured panels and the two images of a row match in size. Both are
    # settled after the data panels exist; the row heights here are the
    # provisional ones the figure is sized from.
    GAPX, GAPY, HEAD = 0.12, 0.16, 0.17                 # inches
    _k = (R - L) / (sum(WR) + WSP * np.mean(WR))
    COLX = [0.35, (L + WR[0] * _k + WSP * np.mean(WR) * _k) * FIGW - 0.60]
    COLW = [COLX[1] - GAPX - COLX[0], FIGW - 0.02 - COLX[1]]
    ROWH = [min(COLW[0] / ASP[0], COLW[1] / ASP[1]),
            min(COLW[0] / ASP[2], COLW[1] / ASP[3])]
    SCH_H = HEAD + ROWH[0] + GAPY + HEAD + ROWH[1]
    DATA_H = 2.42                              # inches, the data row
    H = SCH_H + DATA_H
    fig = plt.figure(figsize=(FIGW, H))

    # the data row keeps the margins it had when it was a figure of its own
    bot = fig.add_gridspec(1, 2, wspace=0.34, left=0.142, right=0.978,
                           top=0.88 * DATA_H / H, bottom=0.235 * DATA_H / H,
                           width_ratios=[1.12, 1.0])
    ax = [fig.add_subplot(bot[0, i]) for i in range(2)]

    # The T1 weight is still needed by the scatter below; the two kinds of
    # pair it counts are now drawn in the schematic rather than plotted.
    t1 = M[M.task == "T1"]
    w1 = float((t1.pairs_within / (t1.pairs_within + t1.pairs_between)).mean())
    print("\nF1   T1 mean within-pair share %.5f" % w1)

    # e: the weight on every panel in the paper, ours and those built by other
    # groups. This is the figure's claim: a reader cannot tell from a published
    # AUROC how little of it is the within-target term, and this says how little.
    # The two non-molecular panels are read from the released table rather than
    # written in, so this bar cannot drift from the analysis behind it.
    NM = pd.read_csv(os.path.join(res, "nonmolecular_decomposition.csv"))
    w_ht = float(NM[NM.dataset == "heart"].w.mean())
    CAT = pd.read_csv(os.path.join(res, "catalysis_summary.csv"))
    w_oc = float(CAT[CAT.kind == "model"].w.mean())
    MAT = pd.read_csv(os.path.join(res, "materials_summary.csv"))
    w_mb = float(MAT[MAT.kind == "model"].w.mean())
    panels = [("heart, sites", w_ht, GREEN),
              ("ChEMBL kinase", 0.0941, GREY), ("GPCR-60", 0.0244, GREY),
              ("M2OR", 0.0033, GREY), ("BindingDB", 0.0018, LBLUE),
              ("OC20-Dense", w_oc, GREEN),
              ("BioSNAP", 0.0004, LBLUE), ("Human", 0.0004, LBLUE),
              ("Matbench", w_mb, GREEN)]
    yy = np.arange(len(panels))
    ax[0].barh(yy, [p[1] for p in panels], 0.70,
               color=[p[2] for p in panels], zorder=3)
    for i, (nm, v, _) in enumerate(panels):
        ax[0].annotate(("%.2f%%" if v >= 1e-4 else "%.4f%%") % (100 * v),
                       xy=(v, i), xytext=(4, 0),
                       textcoords="offset points", fontsize=6.1,
                       va="center", ha="left")
        print("F1e  %-20s w = %.4f" % (nm, v))
    ax[0].set_yticks(yy)
    ax[0].set_yticklabels([p[0] for p in panels], fontsize=6.1)
    ax[0].set_xscale("log")
    ax[0].set_xlim(1.5e-5, 2.2)
    ax[0].set_xlabel("$w$, within-group pair share")
    ax[0].invert_yaxis()
    ax[0].legend(handles=[Patch(facecolor=GREY, label="built here"),
                          Patch(facecolor=LBLUE, label="built by others"),
                          Patch(facecolor=GREEN, label="beyond molecules")],
                 loc="lower right", bbox_to_anchor=(1.06, 0.0), fontsize=5.8, frameon=False,
                 handlelength=1.0, handleheight=0.8, borderpad=0.1,
                 labelspacing=0.22)
    tidy(ax[0]); letter(ax[0], "e")

    # f: the weight and the prior's own strength are different quantities.
    # A reader who knows the literature on target prior bias will ask whether
    # w is just that bias under another name. It is not: BioSNAP and Human
    # carry the same w to the precision shown and their target-only priors
    # differ by 0.09 pooled AUROC, while BindingDB has four times BioSNAP's w
    # and the strongest prior of the four.
    PD = pd.read_csv(os.path.join(res, "public_dti_decomposition.csv"))
    PD = PD[PD.split == "random"]
    pts = []
    for ds, nice in [("bindingdb", "BindingDB"), ("biosnap", "BioSNAP"),
                     ("human", "Human")]:
        g = PD[PD.dataset == ds]
        pts.append((nice, float(g.w.iloc[0]),
                    float(g[g.model == "TargetPrior"].auc_pooled.iloc[0])))
    pts.append(("M2OR", w1,
                float(t1[t1.model == "ReceptorPrior"].auc_pooled.mean())))
    CH = pd.read_csv(os.path.join(res, "chembl_decomp",
                                  "within_receptor_all.csv"))
    ch = CH[CH.task == "T1"] if "task" in CH.columns else CH
    pts.append(("ChEMBL", float(ch.frac_pairs_within.mean()),
                float(ch[ch.model == "ReceptorPrior"].auc_pooled.mean())))
    E = ax[1]
    for nm, wv, pv in pts:
        E.scatter([wv], [pv], s=30, color=DBLUE, zorder=4, linewidth=0)
        print("F1f  %-10s w = %.5f  target-only prior pooled AUROC = %.3f"
              % (nm, wv, pv))
    # Human is the leftmost point and BindingDB the next one up, so Human's
    # label goes to its left or the two run together
    OFF = {"BindingDB": (5, 3, "left"), "BioSNAP": (6, -9, "left"),
           "Human": (0, 7, "center"), "M2OR": (5, -9, "left"),
           "ChEMBL": (-4, 5, "right")}
    for nm, wv, pv in pts:
        dx, dy, ha = OFF[nm]
        E.annotate(nm, xy=(wv, pv), xytext=(dx, dy),
                   textcoords="offset points", fontsize=6.2, ha=ha,
                   color="#444444")
    # BioSNAP and Human are 0.00044 and 0.00036, which print alike at four
    # decimals but are not equal, so the label says similar and not same
    same = [p for p in pts if p[0] in ("BioSNAP", "Human")]
    E.plot([p[1] for p in same], [p[2] for p in same], color=RED,
           linewidth=1.0, zorder=3)
    E.annotate("similar $w$,\n0.088 apart", xy=(np.mean([p[1] for p in same]),
                                                np.mean([p[2] for p in same])),
               xytext=(9, 0), textcoords="offset points", fontsize=6.2,
               ha="left", va="center", color=RED, linespacing=1.3)
    E.set_xscale("log")
    E.set_xlim(1.4e-4, 0.3)
    E.set_ylim(0.70, 0.97)
    E.set_xlabel("$w$, within-group pair share")
    E.set_ylabel("target-only prior,\npooled AUROC")
    tidy(E); letter(E, "f")

    # Panels a to d: the supplied artwork, placed once the data panels are
    # drawn so that each letter can sit at the same x as the letter of the
    # data panel in its column.
    fig.canvas.draw()
    _r = fig.canvas.get_renderer()
    INKX = []
    for _a in ax:
        _bb = _a.yaxis.get_tightbbox(_r)
        INKX.append(_bb.x0 / fig.dpi if _bb is not None and _bb.width > 1.0
                    else _a.get_position().x0 * FIGW)
    COLX = list(INKX)
    COLW = [COLX[1] - GAPX - COLX[0], FIGW - 0.02 - COLX[1]]
    ROWH = [min(COLW[0] / ASP[0], COLW[1] / ASP[1]),
            min(COLW[0] / ASP[2], COLW[1] / ASP[3])]
    for k, img in enumerate(PANELS):
        r, c = divmod(k, 2)
        h = ROWH[r]
        w = h * ASP[k]
        x = COLX[c]
        ytop = H - (HEAD + r * (ROWH[0] + GAPY + HEAD))
        S = fig.add_axes([x / FIGW, (ytop - h) / H, w / FIGW, h / H])
        S.imshow(img, interpolation="antialiased")
        S.set_axis_off()
        fig.text((x - 5.0 / 72.0) / FIGW, (ytop + 0.02) / H, "abcd"[k],
                 fontsize=10, fontweight="bold", va="bottom", ha="left")

    save(fig, out, "nc1.png", bbox=None)


# ------------------------------------------------------------------- figure 2

def figS_identity(res, out):
    """The identity holds on every fold and model: a check, not a finding."""
    W = pd.read_csv(os.path.join(res, "within_receptor.csv"))
    M = W[W.task.isin(["T1", "T2", "T3"]) & W.model.notna()].copy()
    n_all = len(M)
    M = M[(M.pairs_within + M.pairs_between > 0)
          & M.auc_within.notna() & M.auc_between.notna()].copy()
    fig = plt.figure(figsize=(3.4, 3.0))
    ax = fig.add_subplot(111)
    lhs = M.auc_pooled.values
    wv = (M.pairs_within / (M.pairs_within + M.pairs_between)).values
    rhs = wv * M.auc_within.values + (1 - wv) * M.auc_between.values
    err = np.abs(lhs - rhs)
    ax.scatter(lhs, rhs, s=9, color=DBLUE, alpha=0.55, linewidth=0, zorder=3)
    ax.plot([0.2, 1.0], [0.2, 1.0], "--", color="k", linewidth=0.9, zorder=2)
    ax.set_xlabel("pooled AUROC, as reported")
    ax.set_ylabel("rebuilt from the two terms", labelpad=3)
    ax.set_xlim(0.2, 1.0); ax.set_ylim(0.2, 1.0)
    ax.annotate("$w\\,$AUROC$_{\\rm within}+(1-w)\\,$AUROC$_{\\rm between}$\n"
                "%d of %d folds $\\times$ models\n"
                "max $|$difference$|$ = %.0e" % (len(M), n_all, err.max()),
                xy=(0.04, 0.97), xycoords="axes fraction", fontsize=6.3,
                va="top", linespacing=1.35)
    print("\nFS-identity  %d rows, max identity error %.3g" % (len(M), err.max()))
    tidy(ax)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.97, bottom=0.14)
    save(fig, out, "figS_identity.png")


def fig2(res, out):
    """The decomposition by task and model, and the receptor-specific part."""
    W = pd.read_csv(os.path.join(res, "within_receptor.csv"))
    A = pd.read_csv(os.path.join(res, "ablation_receptor_specificity.csv"))
    tasks = ["T1", "T2", "T3"]
    names = {"T1": "T1  new molecule", "T2": "T2  new source",
             "T3": "T3  replication"}

    DATA_H, GAP, SCHW = 2.72, 0.10, FIGW - 0.90
    SCH = 0.17 + SCHW / scheme_aspect("f2a")
    H = DATA_H + GAP + SCH
    fig = plt.figure(figsize=(FIGW, H))
    place_scheme(fig, "f2a", SCHW, FIGW, H)
    gs = fig.add_gridspec(1, 3, wspace=0.34, left=0.085, right=0.985,
                          top=0.955 * DATA_H / H, bottom=0.265 * DATA_H / H)
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]

    # a-c: within / between / pooled, one panel per task
    for j, t in enumerate(tasks):
        S = W[(W.task == t)].groupby("model")[
            ["auc_pooled", "auc_within", "auc_between"]].mean()
        x = np.arange(len(MODELS))
        for i, (col, c, lab) in enumerate([
                ("auc_within", DBLUE, "within target"),
                ("auc_between", LBLUE, "between targets"),
                ("auc_pooled", GREY, "pooled, reported")]):
            v = [S.loc[m, col] if m in S.index else np.nan for m in MODELS]
            # Points on a stem to chance, not bars: the axis cannot start at
            # zero without hiding every difference, and a bar whose length is
            # read as the value must not be cut off at 0.25.
            xs = x + (i - 1) * 0.22
            ax[j].vlines(xs, 0.5, v, color=c, linewidth=1.1, zorder=3)
            ax[j].plot(xs, v, "o", markersize=4.2, markerfacecolor=c,
                       markeredgecolor=c, linestyle="none", zorder=4,
                       label=lab if j == 0 else None)
        ax[j].axhline(0.5, color="k", ls=":", linewidth=0.9, zorder=2)
        ax[j].set_xticks(x)
        ax[j].set_xticklabels([SHORT[m] for m in MODELS], fontsize=5.9)
        ax[j].set_ylim(0.27, 0.93)
        # the task name sits inside the axes, where it cannot collide with a
        # panel letter or run off the figure
        ax[j].annotate(names[t], xy=(0.5, 0.985), xycoords="axes fraction",
                       ha="center", va="top", fontsize=7.6)
        if j == 0:
            ax[j].set_ylabel("AUROC")
        tidy(ax[j])
        print("\nF2%s %s" % ("abc"[j], t))
        for m in MODELS:
            if m in S.index:
                print("     %-14s within %.3f  between %.3f  pooled %.3f"
                      % (m, S.loc[m, "auc_within"], S.loc[m, "auc_between"],
                         S.loc[m, "auc_pooled"]))
    h, l = ax[0].get_legend_handles_labels()
    # The legend belongs to a-c, so it sits once under all three.
    fig.legend(h, l, frameon=False, fontsize=7, ncol=3, handlelength=1.2,
               columnspacing=2.2, loc="lower center",
               bbox_to_anchor=(0.55, 0.002))
    letter(ax[0], "b")
    letter(ax[1], "c")
    letter(ax[2], "d")

    save(fig, out, "nc2.png")


def figS_tasks(res, out):
    """The three task panels' companions, moved out of Figure 2 so that the
    figure carries one message: the prior's between-target term across the
    tasks, the receptor-indicator ablation, and the two ways of aggregating
    the within-target term."""
    W = pd.read_csv(os.path.join(res, "within_receptor.csv"))
    A = pd.read_csv(os.path.join(res, "ablation_receptor_specificity.csv"))
    tasks = ["T1", "T2", "T3"]

    fig = plt.figure(figsize=(FIGW, 2.42))
    gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.085, right=0.985,
                          top=0.94, bottom=0.185)
    ax = {3: fig.add_subplot(gs[0, 0]), 4: fig.add_subplot(gs[0, 1]),
          5: fig.add_subplot(gs[0, 2])}

    # d: the prior's between-target term across tasks -- the T3 inversion
    P = W[W.model == "ReceptorPrior"]
    for j, t in enumerate(tasks):
        v = P[P.task == t].auc_between.dropna().values
        ax[3].scatter(np.full(len(v), j) +
                      np.random.default_rng(4).uniform(-.1, .1, len(v)),
                      v, s=11, color=RED, alpha=0.65, linewidth=0, zorder=3)
        ax[3].plot([j - 0.22, j + 0.22], [v.mean()] * 2, color="k",
                   linewidth=1.4, zorder=4)
        print("FSt-a  %s prior between-target mean %.3f (n=%d)"
              % (t, v.mean(), len(v)))
    ax[3].axhline(0.5, color="k", ls=":", linewidth=0.9, zorder=2)
    ax[3].set_xticks(range(3)); ax[3].set_xticklabels(tasks)
    ax[3].set_ylabel("AUROC$_{\\rm between}$", labelpad=2)
    ax[3].set_xlim(-0.5, 2.5)
    tidy(ax[3]); letter(ax[3], "a")

    # e: fingerprint-only against the full model, within-target, T1
    full = W[(W.task == "T1") & (W.model == "HistGB")].set_index("fold")
    abl = A[(A.task == "T1")].set_index("fold")
    common = [f for f in full.index if f in abl.index]
    fv = full.loc[common, "auc_within"].values
    av = abl.loc[common, "auc_within"].values
    lim = [0.45, 0.80]
    ax[4].plot(lim, lim, "--", color="k", linewidth=0.9, zorder=2)
    ax[4].scatter(av, fv, s=14, color=DBLUE, alpha=0.7, linewidth=0, zorder=3)
    ax[4].set_xlabel("fingerprint only")
    ax[4].set_ylabel("with target indicator")
    ax[4].set_xlim(lim); ax[4].set_ylim(lim)
    ax[4].annotate("mean $+$%.3f\n%d of %d folds"
                   % ((fv - av).mean(), int((fv > av).sum()), len(common)),
                   xy=(0.98, 0.03), xycoords="axes fraction", fontsize=7,
                   ha="right", va="bottom", linespacing=1.3)
    print("FSt-b  T1 within: full %.3f  fingerprint-only %.3f  increment %+.3f "
          "in %d/%d folds" % (fv.mean(), av.mean(), (fv - av).mean(),
                              int((fv > av).sum()), len(common)))
    tidy(ax[4]); letter(ax[4], "b")

    # f: macro against pair-weighted within-target AUROC
    for t, c in zip(tasks, [DBLUE, LBLUE, RED]):
        S = W[(W.task == t) & (W.model != "ReceptorPrior")]
        ax[5].scatter(S.auc_within, S.auc_within_macro, s=11, color=c,
                      alpha=0.6, linewidth=0, zorder=3, label=t)
    ax[5].plot([0.3, 0.95], [0.3, 0.95], "--", color="k", linewidth=0.9,
               zorder=2)
    ax[5].set_xlabel("pair-weighted")
    ax[5].set_ylabel("equal weight per target")
    ax[5].set_xlim(0.3, 0.95); ax[5].set_ylim(0.3, 0.95)
    ax[5].legend(frameon=False, fontsize=7, loc="lower right",
                 handlelength=1.0, borderpad=0.1, labelspacing=0.25)
    tidy(ax[5]); letter(ax[5], "c")

    save(fig, out, "figS_tasks.png")


# ------------------------------------------------------------------- figure 3
def fig3(res, out):
    """Pooled AUROC against what a per-target screen recovers."""
    W = pd.read_csv(os.path.join(res, "within_receptor.csv"))
    S = pd.read_csv(os.path.join(res, "screening_M2OR_T1.csv"))
    SC = pd.read_csv(os.path.join(res, "screening_ChEMBL_T1.csv"))
    SU = pd.read_csv(os.path.join(res, "screening_M2OR_T1_unique_molecules.csv"))
    SP = pd.read_csv(os.path.join(res, "screening_M2OR_T1_pretrained.csv"))
    CD = pd.read_csv(os.path.join(res, "chembl_decomp",
                                  "within_receptor_all.csv"))

    def hits(frame):
        return by_fold(frame).hits_at_budget

    N = pd.read_csv(os.path.join(res, "nested_selection_M2OR_T1.csv"))
    mets = [("hits_at_budget", "actives per\nten assays"),
            ("precision_at_5", "precision@5"),
            ("ef_5", "enrichment\nat 5%")]

    # Two rows: the inversion on top, what it costs below, with the panel
    # carrying the headline number given the width of two.
    fig = plt.figure(figsize=(FIGW, 4.75))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.06], hspace=0.52,
                             left=0.104, right=0.955, top=0.945, bottom=0.085)
    # panel b carries the longest tick labels of the three
    RATIOS, WSP = [1.0, 1.14, 1.12], 0.46     # b and c carry keys above them
    top = outer[0].subgridspec(1, 3, wspace=WSP, width_ratios=RATIOS)
    bot = outer[1].subgridspec(1, 3, wspace=WSP, width_ratios=RATIOS)
    ax = [fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1]),
          fig.add_subplot(top[0, 2]), fig.add_subplot(bot[0, 0]),
          fig.add_subplot(bot[0, 1:3])]

    # a: M2OR -- pooled against actives recovered
    pooled = W[W.task == "T1"].groupby("model").auc_pooled.mean()
    h = hits(S)
    print("\nF3a  M2OR T1")
    scatter_models(ax[0], pooled, h, MODELS, PLACE_M2OR)
    for m in MODELS:
        print("     %-14s pooled %.3f  actives/10 assays %.2f" % (m, pooled[m], h[m]))
    ax[0].set_xlabel("pooled AUROC")
    # two lines, as in d: rotated, a second line widens the label block, and
    # matching them puts both rows' labels and letters on the same left edge
    ax[0].set_ylabel("actives per\nten assays")
    ax[0].annotate("M2OR", xy=(0.03, 0.985),
                   xycoords="axes fraction", ha="left", va="top",
                   fontsize=7.6)
    tidy(ax[0]); fit_texts(ax[0]); letter(ax[0], "a")

    # c: the inversion under three variants of the same comparison
    # The pretrained table carries the Morgan booster alongside the pretrained
    # learners, so the pretrained variant is restricted to the pretrained arm:
    # otherwise the bar would report the Morgan model under a pretrained label.
    variants = [("records", S), ("unique\nmolecules", SU),
                ("pretrained\nembedding",
                 SP[SP.model.str.startswith(("Pretrained", "ReceptorPrior"))])]
    print("F3b  actives per ten assays, prior against best learner")
    xs = np.arange(len(variants))
    for i, (lab, frame) in enumerate(variants):
        hh = hits(frame)
        prior = hh.get("ReceptorPrior", np.nan)
        best_m = hh.drop(index=[m for m in ["ReceptorPrior"] if m in hh.index]).idxmax()
        best = hh[best_m]
        ax[1].bar([i - 0.17], [prior], 0.3, color=RED, zorder=3,
                  label="target prior" if i == 0 else None)
        ax[1].bar([i + 0.17], [best], 0.3, color=DBLUE, zorder=3,
                  label="best learner" if i == 0 else None)
        ax[1].annotate("$+$%.0f%%" % (100 * (best / prior - 1)),
                       xy=(i + 0.17, best), xytext=(0, 3),
                       textcoords="offset points", fontsize=6.5, ha="center")
        print("     %-22s prior %.2f  %s %.2f  (+%.1f%%)"
              % (lab.replace("\n", " "), prior, best_m, best,
                 100 * (best / prior - 1)))
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels([v[0] for v in variants], fontsize=6.8)
    ax[1].set_ylabel("actives per ten assays")
    ax[1].set_ylim(0, 3.45)
    ax[1].legend(frameon=False, fontsize=6.6, loc="upper center", ncol=2,
                 bbox_to_anchor=(0.5, 1.03), handlelength=1.1, borderpad=0.1,
                 columnspacing=1.0)
    tidy(ax[1]); letter(ax[1], "b")

    # c: which model each rule chooses
    print("\nF3c  model chosen by each rule, over 25 outer folds")
    rules = [("pick_pooled", "pooled AUROC"), ("pick_within", "within-target")]
    labs = [SHORT[m] for m in MODELS]
    for i, (col, lab) in enumerate(rules):
        counts = [int((N[col] == m).sum()) for m in MODELS]
        ax[2].barh(np.arange(len(MODELS)) + (i - 0.5) * 0.29, counts, 0.26,
                   color=[DBLUE, GREEN][i], zorder=3, label=lab)
        print("     %-14s " % lab + "  ".join(
            "%s %d" % (m, c) for m, c in zip(MODELS, counts)))
    ax[2].set_yticks(range(len(MODELS)))
    ax[2].set_yticklabels(labs, fontsize=6.8)
    ax[2].set_xlabel("outer folds selecting it")
    # The pairs are drawn tighter than their category spacing, and the axis
    # is extended past the first one, which after the flip below is a clear
    # band across the top. The key goes in that band, inside the axes, rather
    # than squeezed between the bars and the panel above.
    ax[2].set_ylim(-1.26, len(MODELS) - 0.68)
    ax[2].legend(frameon=False, fontsize=6.4, loc="upper center", ncol=2,
                 bbox_to_anchor=(0.5, 1.005), handlelength=0.8,
                 handletextpad=0.35, columnspacing=0.7, borderpad=0.1)
    ax[2].invert_yaxis()
    tidy(ax[2]); letter(ax[2], "c")

    # d: per-fold outcome on the measure the claim rests on
    d = (N.within_hits_at_budget - N.pooled_hits_at_budget).values
    order = np.argsort(d)
    ax[3].bar(np.arange(len(d)), d[order],
              color=[DBLUE if v > 0 else RED for v in d[order]], zorder=3,
              width=0.8)
    ax[3].axhline(0, color="k", linewidth=0.8, zorder=2)
    ax[3].set_xlabel("outer fold, sorted")
    ax[3].set_ylabel("difference in actives\nper ten assays")
    print("F3d  per-fold differences: %d of %d positive, mean %+.3f"
          % (int((d > 0).sum()), len(d), d.mean()))
    tidy(ax[3]); letter(ax[3], "d")

    # e: per-repeat paired differences -- five points per measure
    from scipy import stats
    print("F3e  per-repeat paired differences (within minus pooled)")
    # Each measure is on its own scale, so the advantage is shown as a
    # percentage. The repeat is the unit of inference throughout this paper,
    # so the percentage is formed inside each repeat and the five ratios are
    # what is plotted and summarised, exactly as Methods defines it. Dividing
    # the mean paired difference by the grand pooled mean instead would hold
    # the denominator fixed and give a different interval.
    def repeat_ratio(col):
        g = N.groupby("repeat")
        w = g["within_" + col].mean()
        p = g["pooled_" + col].mean()
        return (100.0 * (w / p - 1.0)).values

    for j, (col, lab) in enumerate(mets):
        rel = repeat_ratio(col)
        ci = stats.t.interval(0.95, len(rel) - 1, loc=rel.mean(),
                              scale=stats.sem(rel))
        ax[4].scatter(rel, np.full(len(rel), j), s=24, color=DBLUE,
                      alpha=0.8, zorder=4, linewidth=0)
        ax[4].plot(ci, [j, j], color=DBLUE, linewidth=1.3, zorder=3)
        ax[4].scatter([rel.mean()], [j], marker="|", s=140,
                      color="k", zorder=5, linewidth=1.1)
        print("     %-22s %s   mean %+.1f%%  CI [%+.1f, %+.1f]"
              % (lab.replace("\n", " "),
                 " ".join("%+.1f%%" % x for x in rel), rel.mean(), *ci))
    # the headline figure the caption and the text quote, printed here so a
    # reader of the log sees the same estimator the panel plots
    gain = repeat_ratio("hits_at_budget").mean()
    print("     headline: %+.1f%% actives at the same assay budget" % gain)
    ax[4].axvline(0, color="k", ls=":", linewidth=0.9, zorder=2)
    ax[4].set_yticks(range(len(mets)))
    ax[4].set_yticklabels([m[1] for m in mets], fontsize=6.8)
    ax[4].set_xlabel("advantage of within-target selection (%)")
    ax[4].set_ylim(-0.6, len(mets) - 0.4)
    ax[4].invert_yaxis()
    tidy(ax[4]); letter(ax[4], "e")

    save(fig, out, "nc3.png", bbox=None)


# ------------------------------------------------------------------- figure 5
def fig5(res, out):
    """Transformations that leave the screen alone, and resampling that does not."""
    O = pd.read_csv(os.path.join(res, "score_offset_M2OR_T1.csv"))
    OC = pd.read_csv(os.path.join(res, "score_offset_ChEMBL_T1.csv"))
    C = pd.read_csv(os.path.join(res, "composition_stress_M2OR_T1.csv"))
    CC = pd.read_csv(os.path.join(res, "composition_stress_ChEMBL_T1.csv"))

    DATA_H, GAP, SCHW = 2.5, 0.10, FIGW_TIGHT - 0.30
    SCH = 0.17 + SCHW / scheme_aspect("f4a")
    H = DATA_H + GAP + SCH
    fig = plt.figure(figsize=(FIGW_TIGHT, H))
    place_scheme(fig, "f4a", SCHW, FIGW_TIGHT, H)
    gs = fig.add_gridspec(1, 3, wspace=0.62, left=0.075, right=0.985,
                          top=0.94 * DATA_H / H, bottom=0.235 * DATA_H / H)
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]

    # a: the pooled AUROC a fixed set of per-target rankings can report
    print("\nF5a  score offsets, gradient boosting")
    for i, (frame, lab, model) in enumerate(
            [(O, "M2OR T1", "HistGB"), (OC, "ChEMBL T1", "RandomForest")]):
        g = frame[frame.model == model]
        lo, act, hi = (g.auc_worst.mean(), g.auc_actual.mean(),
                       g.auc_best.mean())
        ax[0].plot([lo, hi], [i, i], color=GREY, linewidth=5, alpha=0.4,
                   solid_capstyle="butt", zorder=2)
        ax[0].scatter([lo, hi], [i, i], marker="d", s=26, color=GREY,
                      zorder=4, linewidth=0)
        ax[0].scatter([act], [i], s=46, color=DBLUE, zorder=5,
                      edgecolor="white", linewidth=0.7)
        ax[0].annotate("%.3f" % act, xy=(act, i), xytext=(0, 8),
                       textcoords="offset points", fontsize=6.6, ha="center",
                       color=DBLUE)
        within = g.within_actual.mean()
        print("     %-11s %-13s actual %.3f  range %.3f-%.3f  within %.3f "
              "(unchanged by construction)" % (lab, model, act, lo, hi, within))
    ax[0].set_yticks([0, 1])
    ax[0].set_yticklabels(["M2OR\nboosting", "ChEMBL\nforest"], fontsize=6.8)
    ax[0].set_xlabel("pooled AUROC")
    ax[0].set_xlim(0.0, 1.0); ax[0].set_ylim(-0.6, 1.6)
    ax[0].invert_yaxis()
    tidy(ax[0]); letter(ax[0], "b")

    # b: what resampling the target set does to the ranking, M2OR
    # the same bins, with the same half-open convention, as the Supplementary
    # table this panel plots, so a reader can read one off the other
    STRESS_EDGES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0001]

    def binned(frame, a, b):
        f = frame.dropna(subset=["w", "auc_" + a, "auc_" + b]).copy()
        f["bin"] = pd.cut(f.w, STRESS_EDGES, right=False)
        g = f.groupby("bin", observed=True).apply(
            lambda s: pd.Series({"d": (s["auc_" + a] - s["auc_" + b]).mean(),
                                 "w": s.w.mean(), "n": len(s)}),
            include_groups=False)
        return g.dropna()

    def own_w_bin(g, own):
        """Which bar holds the benchmark's own weight.

        The bars sit at equal spacing regardless of how wide their bins are,
        so a line drawn between two of them would claim a position the axis
        cannot carry. The bar itself is marked instead.
        """
        for i, iv in enumerate(g.index):
            if iv.left <= own < iv.right:
                return i
        return None

    def mark_own_w(A, g, own, textxy):
        """Outline the bar whose bin holds the benchmark's own weight.

        A line between two bars would claim a position on an axis that only
        orders the bins, so the bar is outlined and labelled by a leader.
        """
        i = own_w_bin(g, own)
        if i is None:
            return
        h = 0.0
        for p in A.patches:
            if abs(p.get_x() + p.get_width() / 2 - i) < 1e-9:
                p.set_edgecolor("k")
                p.set_linewidth(0.9)
                h = p.get_height()
        A.annotate("benchmark's own\n$w = %g$" % own,
                   xy=(i, h), xycoords="data",
                   xytext=textxy, textcoords="axes fraction",
                   fontsize=6.3, va="center", ha="left", color="#555555",
                   linespacing=1.25,
                   arrowprops=dict(arrowstyle="-", linewidth=0.6,
                                   color="#888888",
                                   shrinkA=1.0, shrinkB=2.0))

    print("F5b  prior minus boosting by w bin, M2OR T1")
    g = binned(C, "ReceptorPrior", "HistGB")
    ax[1].bar(range(len(g)), g.d.values,
              color=[RED if v > 0 else DBLUE for v in g.d.values], zorder=3,
              width=0.78)
    ax[1].axhline(0, color="k", linewidth=0.8, zorder=2)

    ax[1].set_xticks(range(len(g)))
    ax[1].set_xticklabels(["%.2g" % w for w in g.w.values], fontsize=6.3,
                          rotation=45)
    ax[1].set_xlabel("mean $w$ of resampled folds")
    ax[1].set_ylabel("prior $-$ boosting,\npooled AUROC")
    mark_own_w(ax[1], g, 0.0033, (0.12, 0.46))   # M2OR T1's own pair weight
    for i, (d, w, n) in enumerate(zip(g.d.values, g.w.values, g.n.values)):
        print("     w~%.3g  prior-boosting %+.3f  (n=%d)" % (w, d, n))
    tidy(ax[1]); letter(ax[1], "c")

    # c: the same sweep on ChEMBL, where it never reverses
    print("F5c  prior minus boosting by w bin, ChEMBL T1")
    gc = binned(CC, "ReceptorPrior", "HistGB")
    ax[2].bar(range(len(gc)), gc.d.values,
              color=[RED if v > 0 else DBLUE for v in gc.d.values], zorder=3,
              width=0.78)
    ax[2].axhline(0, color="k", linewidth=0.8, zorder=2)
    mark_own_w(ax[2], gc, 0.094, (0.14, 0.26))  # ChEMBL T1's own pair weight
    ax[2].set_xticks(range(len(gc)))
    ax[2].set_xticklabels(["%.2g" % w for w in gc.w.values], fontsize=6.3,
                          rotation=45)
    ax[2].set_xlabel("mean $w$ of resampled folds")
    ax[2].set_ylabel("prior $-$ boosting,\npooled AUROC")
    for d, w, n in zip(gc.d.values, gc.w.values, gc.n.values):
        print("     w~%.3g  prior-boosting %+.3f  (n=%d)" % (w, d, n))
    tidy(ax[2]); letter(ax[2], "d")

    save(fig, out, "nc5.png")


# ------------------------------------------------------------------- figure 6
def fig6(res, out):
    """Where the two orderings agree: a database untouched while the method
    was designed, and the three predictions fixed before a panel was built."""
    G = pd.read_csv(os.path.join(res, "gpcr", "within_receptor_T1.csv"))
    GS = pd.read_csv(os.path.join(res, "gpcr", "screening_T1.csv"))
    PW = pd.read_csv(os.path.join(res, "gpcr", "pair_weight_GPCR60.csv"))
    SC = pd.read_csv(os.path.join(res, "screening_ChEMBL_T1.csv"))
    CD = pd.read_csv(os.path.join(res, "chembl_decomp",
                                  "within_receptor_all.csv"))

    # two rows rather than four across: at a quarter of the page each panel
    # was too narrow for its model names and its axis.
    fig = plt.figure(figsize=(FIGW, 4.45))
    gs = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.52, left=0.085,
                          right=0.985, top=0.955, bottom=0.145)
    C = fig.add_subplot(gs[0, 0])
    ax = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]),
          fig.add_subplot(gs[1, 1])]

    # a: ChEMBL kinases -- a database we had not touched while designing the
    # method, on the axes of Figure 3a, where the two orderings agree.
    cp = CD[CD.task == "T1"].groupby("model").auc_pooled.mean()
    hc = by_fold(SC).hits_at_budget
    present = [m for m in MODELS if m in cp.index and m in hc.index]
    scatter_models(C, cp, hc, present, PLACE_CHEMBL)
    print("\nF6a  ChEMBL kinase T1")
    for m in present:
        print("     %-14s pooled %.3f  actives/10 assays %.2f"
              % (m, cp[m], hc[m]))
    C.set_xlabel("pooled AUROC")
    C.set_ylabel("actives per ten assays")
    C.annotate("ChEMBL kinase", xy=(0.03, 0.985), xycoords="axes fraction",
               ha="left", va="top", fontsize=7.6)
    tidy(C); fit_texts(C); letter(C, "a")

    # a: P1 -- the weight, per fold, against the interval fixed in advance
    w = PW[PW.task == "T1"].w.values
    ax[0].axhspan(0.008, 0.035, color=GREEN, alpha=0.16, zorder=1)
    ax[0].scatter(np.arange(len(w)), np.sort(w), s=14, color=GREEN, zorder=4,
                  linewidth=0)
    ax[0].axhline(w.mean(), color="k", linewidth=1.0, zorder=3)
    ax[0].axhline(1 / 60, color="k", ls=":", linewidth=0.9, zorder=2)
    ax[0].annotate("fixed in advance", xy=(0.03, 0.0355),
                   xycoords=("axes fraction", "data"), fontsize=6.5,
                   ha="left", va="bottom", color=GREEN)
    ax[0].annotate("$1/K$", xy=(len(w) - 0.5, 1 / 60), xytext=(-2, 3),
                   textcoords="offset points", fontsize=6.5, ha="right")
    ax[0].annotate("$w$ = %.4f" % w.mean(), xy=(0.5, w.mean()),
                   xytext=(0, -11), xycoords=("axes fraction", "data"),
                   textcoords="offset points", fontsize=6.8, ha="center")
    ax[0].set_xlabel("fold, sorted")
    ax[0].set_ylabel("$w$")
    ax[0].set_ylim(0.004, 0.044)
    ax[0].annotate("P1", xy=(0.035, 0.955), xycoords="axes fraction",
                   ha="left", va="top", fontsize=7.6, fontweight="bold")
    print("\nF6a  GPCR w: mean %.4f, range %.4f-%.4f, interval [0.008, 0.035]"
          % (w.mean(), w.min(), w.max()))
    tidy(ax[0]); letter(ax[0], "b")

    # b: P2 -- the prior does not lead the pooled metric here
    S = G[G.task == "T1"].groupby("model")[
        ["auc_pooled", "auc_within", "auc_between"]].mean()
    x = np.arange(len(MODELS))
    print("F6b  GPCR T1 decomposition")
    for i, (col, c, lab) in enumerate([("auc_within", DBLUE, "within target"),
                                       ("auc_between", LBLUE, "between targets"),
                                       ("auc_pooled", GREY, "pooled")]):
        v = [S.loc[m, col] if m in S.index else np.nan for m in MODELS]
        # points on a stem to chance, as in Figure 2: the axis cannot start at
        # zero here, and a cut-off bar misreports its own length
        xs = x + (i - 1) * 0.22
        ax[1].vlines(xs, 0.5, v, color=c, linewidth=1.1, zorder=3)
        ax[1].plot(xs, v, "o", markersize=4.2, markerfacecolor=c,
                   markeredgecolor=c, linestyle="none", zorder=4, label=lab)
    ax[1].axhline(0.5, color="k", ls=":", linewidth=0.9, zorder=2)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([SHORT[m] for m in MODELS], fontsize=6.4)
    ax[1].set_ylim(0.47, 0.90)
    ax[1].set_ylabel("AUROC")
    ax[1].legend(frameon=False, fontsize=6.2, loc="upper center",
                 ncol=3, handlelength=0.8, borderpad=0.1, columnspacing=0.9,
                 handletextpad=0.4, bbox_to_anchor=(0.5, -0.22))
    ax[1].annotate("P2", xy=(0.035, 0.955), xycoords="axes fraction",
                   ha="left", va="top", fontsize=7.6, fontweight="bold")
    for m in MODELS:
        if m in S.index:
            print("     %-14s within %.3f  between %.3f  pooled %.3f"
                  % (m, S.loc[m, "auc_within"], S.loc[m, "auc_between"],
                     S.loc[m, "auc_pooled"]))
    tidy(ax[1]); letter(ax[1], "c")

    # c: P3 -- the pooled ordering and the screening ordering agree
    h = by_fold(GS).hits_at_budget
    pooled = S.auc_pooled
    print("F6c  GPCR T1 pooled against actives per ten assays")
    present = [m for m in MODELS if m in h.index and m in pooled.index]
    scatter_models(ax[2], pooled, h, present, PLACE_GPCR)
    for m in present:
        print("     %-14s pooled %.3f  actives/10 assays %.2f"
              % (m, pooled[m], h[m]))
    ax[2].set_xlabel("pooled AUROC")
    ax[2].set_ylabel("actives per ten assays")
    ax[2].margins(x=0.18, y=0.16)
    fit_texts(ax[2])
    ax[2].annotate("P3", xy=(0.035, 0.955), xycoords="axes fraction",
                   ha="left", va="top", fontsize=7.6, fontweight="bold")
    tidy(ax[2]); letter(ax[2], "d")

    save(fig, out, "nc6.png")


# ------------------------------------------------------------------- figure 7
def fig7(res, out):
    """Metric-utility decoupling on three benchmarks assembled by other groups."""
    P = pd.read_csv(os.path.join(res, "public_dti_decomposition.csv"))
    R = P[P.split == "random"].set_index(["dataset", "model"])
    NAMES = {"bindingdb": "BindingDB", "biosnap": "BioSNAP", "human": "Human"}
    PRIOR, LEARN, DEEP = RED, DBLUE, GREEN
    # DrugBAN, trained on the same splits at its published configuration. Every
    # seed is drawn, so a reader can see the spread the bar summarises rather
    # than take a standard deviation on trust.
    dpath = os.path.join(res, "drugban", "drugban_decomposition.csv")
    RAW = pd.read_csv(dpath) if os.path.exists(dpath) else None
    NSEED = int(RAW.seed.nunique()) if RAW is not None else 0
    # Every predictor is summarised over the same five seeds. Reporting a
    # stochastic learner from one fit beside a five-seed mean is not a
    # like-for-like comparison, and on enrichment a single draw of the booster
    # sits more than a standard deviation from its own mean.
    SUM = pd.read_csv(os.path.join(res, "public_dti_summary.csv")) \
            .set_index(["dataset", "model"])
    SWEEP_ALL = pd.read_csv(os.path.join(res, "public_dti_seed_sweep.csv"))

    # Mean attainable EF@5% per benchmark: each eligible screen is bounded by
    # min(k5, n_pos) / (k5 * prevalence), using the same eligibility rule and
    # top-k rounding as the measurement. Labels only, so it is model-free.
    CEIL = {}
    for ds in ("bindingdb", "biosnap"):
        f = os.path.join(res, "drugban",
                         "%s_random_seed42_test_predictions.csv" % ds)
        if not os.path.exists(f):
            continue
        t = pd.read_csv(f)
        b = []
        for _, g in t.groupby("Protein"):
            y = g["Y"].to_numpy(int)
            if len(y) < 10 or y.sum() < 1 or y.sum() == len(y):
                continue
            k5 = max(1, int(round(0.05 * len(y))))
            b.append(min(k5, int(y.sum())) / (k5 * y.mean()))
        CEIL[ds] = float(np.mean(b))
        print("F7d  %-10s %d eligible screens, mean EF@5%% ceiling %.3f"
              % (ds, len(b), CEIL[ds]))

    fig = plt.figure(figsize=(FIGW_TIGHT, 4.3))
    gs = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.44,
                          left=0.085, right=0.985, top=0.955, bottom=0.095)
    ax = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    # d carries its categories as y tick labels, which run far to the left of
    # its axes and reached into c. It is narrowed and moved right so that the
    # labels start clear of the panel beside it.
    p = ax[3].get_position()
    ax[3].set_position([p.x0 + 0.085, p.y0, p.width - 0.085, p.height])

    # a-c: five predictors, three ways of scoring them. The two extra
    # learners are the paper's own reference models at the same fixed settings
    # (run_benchmark.py), added so that the public benchmarks carry the same
    # model set as the panels built here.
    # Human carries a single screen with at least ten records and both classes,
    # so its screening column is not reported anywhere in this paper; the figure
    # omits it rather than drawing a bar the text says not to read.
    ARMS = [("TargetPrior", "target-only prior", PRIOR),
            ("MorganLogistic", "logistic", LBLUE),
            ("MorganRandomForest", "random forest", GREY),
            ("MorganHistGB", "gradient boosting", DBLUE),
            ("DrugBAN", "DrugBAN (%d seeds)" % NSEED, DEEP)]
    MEAS = [("auc_pooled", "pooled AUROC", None, None),
            ("auc_within", "within-target AUROC", None, None),
            ("ef_5", "enrichment at 5%", 1.0, ("bindingdb", "biosnap"))]
    for j, (col, lab, ref, only) in enumerate(MEAS):
        A = ax[j]
        is_auc = col.startswith("auc_")
        dss = [d for d in NAMES if not np.isnan(R.loc[(d, "TargetPrior"), col])
               and (only is None or d in only)]
        x = np.arange(len(dss))
        W = 0.155
        offs = np.linspace(-2, 2, len(ARMS)) * (W + 0.012)
        vals = {}
        for (arm, albl, c), off in zip(ARMS, offs):
            v, e = [], []
            for d in dss:
                if (d, arm) in SUM.index:
                    v.append(float(SUM.loc[(d, arm), col]))
                    e.append(float(SUM.loc[(d, arm), col + "_sd"]))
                else:
                    # Human is absent from the summary file, so its mean and
                    # spread are taken from the per-seed sweep here rather
                    # than from the single fit the decomposition table holds:
                    # a one-draw bar beside five-seed bars is not like for
                    # like, and the Supplementary table reports the mean.
                    q = SWEEP_ALL[(SWEEP_ALL.dataset == d)
                                  & (SWEEP_ALL.model == arm)
                                  & (SWEEP_ALL.split == "random")][col]
                    if len(q):
                        v.append(float(q.mean()))
                        e.append(float(q.std(ddof=1)) if len(q) > 1 else 0.0)
                    else:
                        v.append(R.loc[(d, arm), col] if (d, arm) in R.index
                                 else np.nan)
                        e.append(0.0)
            A.bar(x + off, v, W, color=c, zorder=3, yerr=e,
                  error_kw=dict(lw=0.7, capsize=1.2),
                  label=albl if j == 0 else None)
            src = (RAW.rename(columns={"dataset": "dataset"})
                   if arm == "DrugBAN" else
                   SWEEP_ALL[(SWEEP_ALL.model == arm)
                             & (SWEEP_ALL.split == "random")])
            for xi, d in enumerate(dss):
                if src is None or d not in set(src.dataset):
                    continue
                pts = src[src.dataset == d][col].to_numpy(float)
                if len(pts) < 2:
                    continue
                A.scatter(np.full(len(pts), xi + off), pts, s=2.0,
                          facecolor="white", edgecolor="#333333",
                          linewidths=0.35, zorder=5, clip_on=False,
                          label="individual seeds"
                          if (j == 0 and xi == 0 and arm == "DrugBAN")
                          else None)
            vals[arm] = (v, off)
        if ref is not None:
            A.axhline(ref, color="k", ls=":", linewidth=0.9, zorder=2)
            A.annotate("chance", xy=(0.012, ref),
                       xycoords=("axes fraction", "data"),
                       xytext=(0, 2), textcoords="offset points", fontsize=6.8,
                       ha="left", va="bottom", color="#555555")
            for xi, d in enumerate(dss):
                A.plot([xi - 0.46, xi + 0.46], [CEIL[d]] * 2, ls=(0, (4, 2)),
                       color="#777777", lw=0.9, zorder=4)
                A.annotate("%.2f" % CEIL[d], xy=(xi + 0.46, CEIL[d]),
                           xytext=(2, 0), textcoords="offset points",
                           fontsize=5.8, ha="left", va="center",
                           color="#777777")
        if col == "auc_within":
            A.axhline(0.5, color="k", ls=":", linewidth=0.9, zorder=2)
        if is_auc:
            A.set_ylim(0, 1.0)
            A.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        else:
            top = max([np.nanmax(v) for v, _ in vals.values()]
                      + [CEIL[d] for d in dss if d in CEIL])
            A.set_ylim(0, top * 1.10)
        # Five bars per group leave no room for a legible in-bar label at
        # journal size, so only the chemistry-free prior is written on the
        # figure; every other value is in Supplementary Table S11.
        fmt = "%.2f" if col == "ef_5" else "%.3f"
        for arm, (v, off) in vals.items():
            if arm != "TargetPrior":
                continue
            # in the enrichment panel the chance line and the attainable
            # ceiling both sit beside the prior's bar, so the label goes
            # inside it there and above it where there is clear space
            inside = not is_auc
            for xi, val in enumerate(v):
                if np.isnan(val):
                    continue
                A.annotate(fmt % val, xy=(xi + off, val), ha="center",
                           textcoords="offset points", fontsize=6.2,
                           xytext=(0, -3.0) if inside else (0, 2.5),
                           va="top" if inside else "bottom",
                           color="white" if inside else "#1f4e79",
                           rotation=90, zorder=6)
        A.set_xticks(x)
        A.set_xticklabels([NAMES[d] for d in dss], fontsize=7.4)
        A.set_ylabel(lab, fontsize=8.0)
        if j == 0:
            A.legend(frameon=False, fontsize=6.0, loc="upper left", ncol=3,
                     handlelength=1.0, borderpad=0.1, columnspacing=1.0,
                     handletextpad=0.4, bbox_to_anchor=(-0.02, -0.14))
        tidy(A); letter(A, "abc"[j])
        print("F7%s  %s" % ("bcd"[j], lab))
        for arm, (v, _) in vals.items():
            print("     %-19s " % arm + "  ".join(
                "%s %.4f" % (NAMES[d], x_) for d, x_ in zip(dss, v)
                if not np.isnan(x_)))

    # d: what the pooled metric does to the gap between the prior and the
    # deep model on BindingDB -- the same two models, two measures.
    D = ax[3]
    pri = SUM.loc[("bindingdb", "TargetPrior")]
    dpn = SUM.loc[("bindingdb", "DrugBAN")]
    gaps = [("pooled AUROC", float(dpn.auc_pooled - pri.auc_pooled), GREY),
            ("within-target\nAUROC", float(dpn.auc_within - pri.auc_within),
             DBLUE)]
    yy = np.arange(len(gaps))
    D.barh(yy, [g[1] for g in gaps], 0.40, color=[g[2] for g in gaps],
           zorder=3)
    for i, (lab, v, _) in enumerate(gaps):
        # four decimals, the precision the Supplementary table carries: at
        # three the pooled gap rounds to 0.061 and the ratio no longer
        # reproduces from the printed numbers
        D.annotate("%.4f" % v, xy=(v, i), xytext=(4, 0),
                   textcoords="offset points", va="center", ha="left",
                   fontsize=7.4)
    ratio = gaps[1][1] / gaps[0][1]
    D.set_yticks(yy)
    D.set_yticklabels([g[0] for g in gaps], fontsize=7.0)
    D.set_xlim(0, 0.50)
    D.set_ylim(-0.75, 1.55)
    D.set_xlabel("DrugBAN minus the target-only prior,\nBindingDB")
    D.invert_yaxis()
    print("F7d  BindingDB  pooled gap %.4f  within gap %.4f  ratio %.2f"
          % (gaps[0][1], gaps[1][1], ratio))
    tidy(D); letter(D, "d")

    save(fig, out, "nc7.png")



def fig8(res, out):
    """Beyond molecular screening: catalysis (OC20-Dense) and materials
    (Matbench Discovery).  Every value is read from released tables."""
    from scipy.stats import kendalltau
    PRIOR = RED
    RS = pd.read_csv(os.path.join(res, "catalysis_relaxed_summary.csv"), index_col=0)
    RB = pd.read_csv(os.path.join(res, "catalysis_relaxed_boot.csv"))
    PT = pd.read_csv(os.path.join(res, "catalysis_pretrained_summary.csv"), index_col=0)
    MT = pd.read_csv(os.path.join(res, "materials_summary.csv"), index_col=0)

    DATA_H, GAP, SCHW = 5.0, 0.10, 6.60
    SCH = 0.17 + SCHW / scheme_aspect("f6a")
    H = DATA_H + GAP + SCH
    fig = plt.figure(figsize=(FIGW_TIGHT, H))
    place_scheme(fig, "f6a", SCHW, FIGW_TIGHT, H)
    gs = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.52, left=0.085,
                          right=0.985, top=0.95 * DATA_H / H,
                          bottom=0.10 * DATA_H / H)
    ax = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]

    # a: same two checkpoints before and after ML relaxation, and the prior
    MOD = [("GemNet-OC", DBLUE), ("EqV2-31M", LBLUE)]
    print("\nF8a  OC20-Dense, 80 sampled systems")
    for m, c in MOD:
        sp, rl = RS.loc[m + " single-point"], RS.loc[m + " relaxed"]
        ax[0].annotate("", xy=(rl.pooled, rl.found), xytext=(sp.pooled, sp.found),
                       arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1,
                                       shrinkA=3, shrinkB=3), zorder=3)
        ax[0].scatter([sp.pooled], [sp.found], s=22, facecolor="white",
                      edgecolor=c, linewidth=1.1, zorder=4)
        ax[0].scatter([rl.pooled], [rl.found], s=26, color=c, zorder=4)
        ax[0].annotate(m + ", relaxed", xy=(rl.pooled, rl.found),
                       xytext=(7, 2 if m.startswith("EqV2") else -8),
                       textcoords="offset points", ha="left", fontsize=6.3,
                       color=c)
        print("     %-10s single-point pooled %.4f found %.3f -> relaxed pooled "
              "%.4f found %.3f" % (m, sp.pooled, sp.found, rl.pooled, rl.found))
    pr = RS.loc["System prior"]
    ax[0].scatter([pr.pooled], [pr.found], s=30, color=PRIOR, marker="D",
                  zorder=4)
    ax[0].annotate("system prior", xy=(pr.pooled, pr.found), xytext=(0, 6),
                   textcoords="offset points", ha="center", fontsize=6.3,
                   color=PRIOR)
    ax[0].annotate("single-point", xy=(sp.pooled, sp.found),
                   xytext=(8, -4), textcoords="offset points", ha="left",
                   va="center", fontsize=6.3, color="#555555")
    print("     prior pooled %.4f found %.3f" % (pr.pooled, pr.found))
    ax[0].set_xlabel("pooled AUROC")
    ax[0].set_ylabel("successes per ten DFT calls")
    ax[0].set_xlim(0.55, 0.84)
    tidy(ax[0]); letter(ax[0], "b")

    # b: the change from relaxation, within against pooled, with D
    print("F8b  relaxed minus single-point, 95% cluster-bootstrap intervals")
    xs = np.arange(len(MOD))
    for k, (q, lab, alpha) in enumerate([("within", "within a system", 1.0),
                                         ("pooled", "pooled", 0.45)]):
        for i, (m, c) in enumerate(MOD):
            r = RB[(RB.a == m + " relaxed") & (RB.b == m + " single-point")].iloc[0]
            v, lo, hi = r["d_" + q], r[q + "_lo"], r[q + "_hi"]
            xx = i + (k - 0.5) * 0.36
            ax[1].bar(xx, v, 0.32, color=c, alpha=alpha, zorder=3,
                      hatch=None if k == 0 else "///", edgecolor="white",
                      linewidth=0.5, label=lab if i == 0 else None)
            ax[1].errorbar(xx, v, yerr=[[v - lo], [hi - v]], color="k",
                           lw=0.8, capsize=2, zorder=4)
            print("     %-10s %-7s %+.4f [%+.4f, %+.4f]" % (m, q, v, lo, hi))
    for i, (m, c) in enumerate(MOD):
        r = RB[(RB.a == m + " relaxed") & (RB.b == m + " single-point")].iloc[0]
        ax[1].annotate("$D$ = %+.2f\n[%+.2f, %+.2f]" % (
            r.D_within_minus_pooled, r.D_lo, r.D_hi), xy=(i, 0.45),
            ha="center", fontsize=7.0)
        print("     %-10s D = %+.4f [%+.4f, %+.4f]" % (
            m, r.D_within_minus_pooled, r.D_lo, r.D_hi))
    ax[1].axhline(0, color="k", lw=0.7)
    ax[1].set_xticks(xs); ax[1].set_xticklabels([m for m, _ in MOD])
    ax[1].set_ylabel("AUROC change on relaxation")
    ax[1].set_ylim(-0.06, 0.70)
    ax[1].legend(loc="upper center", fontsize=6.4, frameon=False, ncol=2,
                 bbox_to_anchor=(0.5, 1.06), handlelength=1.2,
                 columnspacing=1.6, borderpad=0.1)
    tidy(ax[1]); letter(ax[1], "c")

    # c: every published OC20 checkpoint that ran, single-point, all systems
    print("F8c  published OC20 checkpoints, group-seen, all 973 systems")
    pub = PT[PT.kind == "published"]
    fo = pub.index.str.contains("force-only")
    ax[2].scatter(pub.pooled[~fo], pub.found[~fo], s=14, color=DBLUE, zorder=3,
                  label="energy-trained")
    ax[2].scatter(pub.pooled[fo], pub.found[fo], s=14, facecolor="white",
                  edgecolor=DBLUE, linewidth=0.9, zorder=3,
                  label="force-only")
    p0 = PT.loc["System prior"]
    ax[2].scatter([p0.pooled], [p0.found], s=30, color=PRIOR, marker="D", zorder=4)
    ax[2].annotate("system prior", xy=(p0.pooled, p0.found), xytext=(-2, 7),
                   textcoords="offset points", ha="right", fontsize=6.3,
                   color=PRIOR)
    ax[2].axvline(0.5, color="k", ls=":", lw=0.8)
    print("     prior pooled %.4f found %.3f; exceeds %d of %d on pooled, "
          "recovers fewer than %d" % (p0.pooled, p0.found,
                                      int((pub.pooled < p0.pooled).sum()), len(pub),
                                      int((pub.found > p0.found).sum())))
    ax[2].set_xlabel("pooled AUROC")
    ax[2].set_ylabel("successes per ten DFT calls")
    ax[2].legend(loc="center right", fontsize=6.4, frameon=False,
                 bbox_to_anchor=(1.03, 0.62), handlelength=1.0,
                 borderpad=0.1, labelspacing=0.3)
    tidy(ax[2]); letter(ax[2], "d")

    # d: Matbench Discovery, pooled against within, 67 models and the MP prior
    mods = MT[MT.kind == "model"]
    tau = kendalltau(mods.pooled, mods.within).statistic
    ax[3].scatter(mods.within, mods.pooled, s=10, color=DBLUE, zorder=3)
    q = MT[MT.kind == "prior"].iloc[0]
    ax[3].scatter([q.within], [q.pooled], s=30, color=PRIOR, marker="D", zorder=4)
    ax[3].annotate("Materials Project prior", xy=(q.within, q.pooled),
                   xytext=(6, 0), textcoords="offset points", va="center",
                   fontsize=6.3, color=PRIOR)
    ax[3].annotate("%d models, $w$ = %.6f\nKendall $\\tau$ = %.2f" % (
        len(mods), mods.w.mean(), tau), xy=(0.04, 0.96), xycoords="axes fraction",
        va="top", fontsize=6.3)
    print("F8d  Matbench: %d models, w %.6f, tau(pooled, within) %.4f; prior "
          "pooled %.4f within %.4f" % (len(mods), mods.w.mean(), tau, q.pooled,
                                       q.within))
    ax[3].set_xlabel("within-system AUROC")
    ax[3].set_ylabel("pooled AUROC")
    tidy(ax[3]); letter(ax[3], "e")

    save(fig, out, "nc8.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default=".")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # keys are the manuscript's figure numbers; the file each one writes is
    # named for the function that draws it, which is what main5.tex includes
    jobs = {"1": (fig1, "nc1.png"), "2": (fig2, "nc2.png"),
            "3": (fig3, "nc3.png"), "4": (fig5, "nc5.png"),
            "5": (fig7, "nc7.png"), "6": (fig8, "nc8.png"),
            "7": (fig6, "nc6.png"),
            "i": (figS_identity, "figS_identity.png"),
            "t": (figS_tasks, "figS_tasks.png")}
    for k, (fn, name) in jobs.items():
        if a.only and k not in a.only:
            continue
        fn(a.res, a.out)
        print("\nwrote %s  (manuscript Figure %s)" % (name, k)
              if k.isdigit() else "\nwrote %s" % name)
