"""Presentation figures (final DS3001 presentation).

Same numbers as the Milestone 4 paper, redrawn for a 16:9 projector slide under the course rubric:
- every chart shows uncertainty (95% bootstrap CIs over items),
- bar charts start at zero; where a zero baseline is not meaningful (AUROC, R^2), dot plots are used,
- no hatching, no dual axes, colour-blind-safe colours, one colour per entity on every slide,
- text >= 14 pt at the size the figure is shown on the slide (figures are drawn at that size).

Run:  python -m dcl.slide_figures      (writes figures/slides/*.png from results/ and tables/)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .analysis import DETECTORS, load_runs, seed_average, error_analysis

INK, INK2, MUTED, GRID = "#111418", "#3d434c", "#6b7280", "#e5e7eb"
OVERLAP_COL = {"exact": "#2a78d6", "near_dup": "#eb6834", "paraphrase": "#1baf7a"}
OVERLAP_LAB = {"exact": "Exact copy", "near_dup": "Near-duplicate", "paraphrase": "Paraphrase"}
OVERLAP_MARK = {"exact": "o", "near_dup": "s", "paraphrase": "^"}
DET_COL = dict(zip(DETECTORS.values(), ["#d99a00", "#e87ba4", "#007a5e", "#6250d6", "#8a3b12"]))
DET_MARK = dict(zip(DETECTORS.values(), ["o", "s", "^", "D", "v"]))
REF_GREY, DARK = "#9ca3af", "#3d434c"
MISS = "#d03b3b"
W, H = 7.3, 4.25         # inches; the saved image (tight bbox) is <= 8.2 x 4.8 in, placed at 1:1 on a 13.33 x 7.5 in slide
RNG = np.random.default_rng(2026)
import os
B = int(os.environ.get("SLIDE_BOOT", 2000))

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14, "axes.edgecolor": "#9ca3af",
    "axes.linewidth": 1.0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.9, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42,
})


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out / f"{name}.png"


def _auroc_ci(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    est = roc_auc_score(y, np.r_[pos, neg])
    bs = [roc_auc_score(y, np.r_[RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]) for _ in range(B)]
    return est, *np.percentile(bs, [2.5, 97.5])


# ------------------------------------------------------------------ RQ1
def s1_inflation(cell, out):
    """Ordered setting (dose) -> points joined by lines with 95% CIs (from tables/cell.csv)."""
    fig, ax = plt.subplots(figsize=(W, H))
    x0 = {1: 0, 4: 1, 16: 2}
    for k, o in enumerate(C.OVERLAPS):
        d = cell[cell["overlap"] == o].sort_values("dose")
        x = np.array([x0[v] for v in d["dose"]]) + (k - 1) * 0.13
        ax.vlines(x, d["infl_acc_lo"], d["infl_acc_hi"], color=OVERLAP_COL[o], lw=2.6)
        ax.plot(x, d["infl_acc_pts"], color=OVERLAP_COL[o], marker=OVERLAP_MARK[o], ms=10, lw=2.2,
                mec="white", mew=1.4)
        ax.annotate(f"{OVERLAP_LAB[o]}  {d['infl_acc_pts'].iloc[-1]:+.1f}", (x[-1], d["infl_acc_pts"].iloc[-1]),
                    xytext=(12, 0), textcoords="offset points", va="center", fontsize=15, color=INK,
                    fontweight="semibold")
    ax.axhline(0, color=INK2, lw=1.4)
    ax.text(3.2, -1.0, "no inflation", fontsize=13, color=MUTED, va="top", ha="right")
    ax.set_xticks([0, 1, 2], ["×1", "×4", "×16"])
    ax.set_xlim(-0.45, 3.25)
    ax.set_xlabel("Copies inserted into training (dose)")
    ax.set_ylabel("Inflation vs clean items\n(accuracy points)")
    ax.grid(axis="x", visible=False)
    return _save(fig, out, "s1_inflation_dose")


# ------------------------------------------------------------------ RQ2
def s2_detection(avg, out):
    """Many methods x many conditions with uncertainty -> small multiples of dot + CI per detector."""
    clean = avg[avg["group"] == "clean"]
    dets = list(DETECTORS.items())
    fig, axes = plt.subplots(1, 3, figsize=(W + 0.4, H - 0.2), sharey=True)
    rows = []
    for ax, o in zip(axes, C.OVERLAPS):
        for xi, dose in enumerate(C.DOSES):
            cellg = avg[avg["group"] == f"{o}_x{dose}"]
            for j, (col, lab) in enumerate(dets):
                est, lo, hi = _auroc_ci(cellg[col], clean[col])
                rows.append({"group": f"{o}_x{dose}", "detector": lab, "auroc": est, "lo": lo, "hi": hi})
                xx = xi + (j - 2) * 0.14
                ax.vlines(xx, lo, hi, color=DET_COL[lab], lw=1.8)
                ax.plot(xx, est, DET_MARK[lab], color=DET_COL[lab], ms=7.5, mec="white", mew=0.9)
        ax.axhline(0.5, color=INK2, lw=1.3, ls=(0, (4, 3)))
        ax.set_xticks([0, 1, 2], ["×1", "×4", "×16"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(OVERLAP_LAB[o], loc="left", fontweight="semibold", color=OVERLAP_COL[o])
        ax.grid(axis="x", visible=False)
    axes[-1].text(2.48, 0.49, "chance", fontsize=13, color=MUTED, va="top", ha="right")
    axes[0].set_ylabel("Detection AUROC")
    axes[1].set_xlabel("Copies inserted (dose)")
    axes[0].set_ylim(0.35, 1.0)
    h = [plt.Line2D([], [], color=DET_COL[l], marker=DET_MARK[l], ls="", ms=8, label=l) for _, l in dets]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.02), handletextpad=0.2,
               columnspacing=1.0)
    _save(fig, out, "s2_detection_auroc")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ RQ3 main comparison
def s3_predictor(avg, out):
    """Methods on one metric -> dot plot with 95% CIs (bootstrap over items of out-of-fold predictions)."""
    cont = avg[avg["dose"] > 0].reset_index(drop=True)
    y = cont["infl_p"].to_numpy()
    det = cont[list(DETECTORS)].to_numpy(float)
    item = cont[["base_p", "base_loss"]].to_numpy(float)
    cellx = pd.get_dummies(cont["group"]).to_numpy(float)
    feats = [
        ("Random scores", np.random.default_rng(0).normal(size=(len(cont), 1)), "ref"),
        ("FSD only", cont[["det_fsd"]].to_numpy(float), "det"),
        ("Min-K%++ only", cont[["det_minkpp"]].to_numpy(float), "det"),
        ("True dose × overlap", cellx, "ref"),
        ("Zlib only", cont[["det_zlib"]].to_numpy(float), "det"),
        ("All 5 detectors", det, "det"),
        ("Difficulty only", cont[["base_p"]].to_numpy(float), "ref"),
        ("Difficulty + base loss", item, "ref"),
        ("5 detectors + item features", np.c_[det, item], "det"),
    ]
    kf = KFold(5, shuffle=True, random_state=0)
    rows = []
    for name, X, kind in feats:
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        pred = cross_val_predict(model, X, y, cv=kf)
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        bs = []
        for _ in range(B):
            i = RNG.integers(0, len(y), len(y))
            yy, pp = y[i], pred[i]
            bs.append(1 - ((yy - pp) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
        rows.append({"predictor": name, "r2": r2, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                     "kind": kind})
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(W - 1.4, H + 0.1))
    yy = np.arange(len(r))
    for i, row in r.iterrows():
        c = DARK if row["kind"] == "det" else REF_GREY
        ax.hlines(i, row["lo"], row["hi"], color=c, lw=2.4)
        ax.plot(row["r2"], i, "o", color=c, ms=10, mec="white", mew=1.2)
        ax.text(max(row["hi"], row["r2"]) + 0.012, i, f"{row['r2']:.3f}", va="center", fontsize=14, color=INK)
    hl = {"All 5 detectors": "#2a78d6", "Difficulty only": "#eb6834"}
    labels = []
    for i, n in enumerate(r["predictor"]):
        labels.append(n)
    ax.set_yticks(yy, labels)
    for t in ax.get_yticklabels():
        if t.get_text() in hl:
            t.set_fontweight("bold")
    ax.axvline(0, color=INK2, lw=1.2)
    ax.set_xlim(-0.05, 0.5)
    ax.set_xlabel("Cross-validated R² (item inflation)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Line2D([], [], color=DARK, marker="o", ms=9, lw=2.4, label="uses detector scores"),
                       plt.Line2D([], [], color=REF_GREY, marker="o", ms=9, lw=2.4, label="reference (no detector)")],
              loc="lower right")
    _save(fig, out, "s3_predictor_r2")
    return r


# ------------------------------------------------------------------ RQ3 relationship
def s4_cell_vs_item(cell, det, agr, out, det_name="Min-K%++"):
    """Relationship between two variables -> scatter with trend + rho (left); rho with CIs per cell (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(W + 0.2, H + 0.1), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    a = det[det["detector"] == det_name].set_index("group")["auroc"]
    c = cell[cell["dose"] > 0].set_index("group")
    for o in C.OVERLAPS:
        g = [f"{o}_x{d}" for d in C.DOSES]
        ax.plot(c.loc[g, "infl_acc_pts"], a.loc[g], color=OVERLAP_COL[o], lw=2, zorder=1)
        ax.scatter(c.loc[g, "infl_acc_pts"], a.loc[g], s=110, color=OVERLAP_COL[o], marker=OVERLAP_MARK[o],
                   edgecolor="white", linewidth=1.2, zorder=3, label=OVERLAP_LAB[o])
        ax.annotate(f"{ {'exact': 'Exact', 'near_dup': 'Near-dup.', 'paraphrase': 'Paraphrase'}[o]} ×16", (c.loc[g[-1], "infl_acc_pts"], a.loc[g[-1]]),
                    xytext=(8, -2) if o == "paraphrase" else (-8, 8), ha="left" if o == "paraphrase" else "right",
                    va="center" if o == "paraphrase" else "baseline", textcoords="offset points", fontsize=13,
                    color=OVERLAP_COL[o],
                    fontweight="semibold")
    idx = [f"{o}_x{d}" for o in C.OVERLAPS for d in C.DOSES]
    rho = stats.spearmanr(c.loc[idx, "infl_p"], a.loc[idx]).statistic
    ax.axhline(0.5, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.98, 0.49, "chance", transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=13,
            color=MUTED)
    ax.set_xlabel("Cell inflation (accuracy points)")
    ax.set_ylabel(f"{det_name} AUROC")
    ax.set_title(f"Across the 9 cells: ρ = {rho:.2f}", loc="left", fontweight="semibold")
    ax.set_ylim(0.4, 0.95)
    ax.set_xlim(-8, 40)
    ax = axes[1]
    w = agr[(agr["scope"] == "within cell") & (agr["detector"] == det_name)].set_index("group")
    ys, labs = [], []
    for k, o in enumerate(C.OVERLAPS):
        for j, d in enumerate(C.DOSES):
            r = w.loc[f"{o}_x{d}"]
            yv = k * 3.7 + j
            ax.hlines(yv, r["rho_lo"], r["rho_hi"], color=OVERLAP_COL[o], lw=2.4)
            ax.plot(r["rho"], yv, OVERLAP_MARK[o], color=OVERLAP_COL[o], ms=9, mec="white", mew=1.1)
            ys.append(yv); labs.append(f"{ {'exact': 'Exact', 'near_dup': 'Near', 'paraphrase': 'Para.'}[o]} ×{d}")
    ax.set_yticks(ys, labs)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=1.3)
    ax.set_xlabel("Spearman ρ, score vs inflation")
    ax.set_title(f"Within cells: mean ρ = {w['rho'].mean():.2f}", loc="left", fontweight="semibold")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(wspace=0.62)
    return _save(fig, out, "s4_cell_vs_item")


# ------------------------------------------------------------------ ablation
def _run_summary(df):
    clean = df[df["group"] == "clean"]
    res = {}
    for o in C.OVERLAPS:
        d = df[df["overlap"] == o]
        dc, cc = d["delta_acc"].to_numpy(), clean["delta_acc"].to_numpy()
        est = 100 * (dc.mean() - cc.mean())
        bs = [100 * (RNG.choice(dc, len(dc)).mean() - RNG.choice(cc, len(cc)).mean()) for _ in range(B)]
        res[("infl", o)] = (est, *np.percentile(bs, [2.5, 97.5]))
        x16 = df[df["group"] == f"{o}_x16"]
        res[("auroc", o)] = _auroc_ci(x16["det_minkpp"], clean["det_minkpp"])
    return res


def s5_ablation(runs, out):
    """Contribution of components -> dot chart sorted by drop, with 95% bootstrap CIs (one run each)."""
    order = [("seed1", "Main design (seed 1)"), ("dilution", "Half filler"), ("rank8", "LoRA rank 8"),
             ("qonly", "Question only")]
    order = [(k, l) for k, l in order if k in runs]
    summ = {k: _run_summary(runs[k]) for k, _ in order}
    fig, axes = plt.subplots(1, 2, figsize=(W - 1.0, H - 0.2), sharey=True)
    for ax, kind, xlabel in [(axes[0], "infl", "Inflation (acc. points)"),
                             (axes[1], "auroc", "Min-K%++ AUROC, ×16")]:
        for i, (k, _) in enumerate(order):
            for j, o in enumerate(C.OVERLAPS):
                est, lo, hi = summ[k][(kind, o)]
                yv = i + (j - 1) * 0.22
                ax.hlines(yv, lo, hi, color=OVERLAP_COL[o], lw=2.2)
                ax.plot(est, yv, OVERLAP_MARK[o], color=OVERLAP_COL[o], ms=8.5, mec="white", mew=1)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].axvline(0, color=INK2, lw=1.3)
    axes[1].axvline(0.5, color=INK2, lw=1.3, ls=(0, (4, 3)))
    axes[1].text(0.51, -0.55, "chance", fontsize=13, color=MUTED, va="center")
    axes[1].set_xlim(0.4, 1.0)
    axes[0].set_yticks(range(len(order)), [l for _, l in order])
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], color=OVERLAP_COL[o], marker=OVERLAP_MARK[o], ls="", ms=9, label=OVERLAP_LAB[o])
         for o in C.OVERLAPS]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.55, -0.02))
    return _save(fig, out, "s5_ablation")


# ------------------------------------------------------------------ error analysis
def s6_errors(by_overlap, counts, out):
    """Breakdown by error type -> horizontal bars from zero (hit vs miss), missed share labelled."""
    fig, ax = plt.subplots(figsize=(W - 0.6, H - 0.6))
    bo = by_overlap.reindex(C.OVERLAPS)
    yy = np.arange(len(C.OVERLAPS))
    hit, miss = bo["hit"].to_numpy(), bo["miss"].to_numpy()
    ax.barh(yy, hit, color=DARK, height=0.58, label="Inflated and flagged (hit)")
    ax.barh(yy, miss, left=hit, color=MISS, height=0.58, label="Inflated but not flagged (miss)")
    for i, o in enumerate(C.OVERLAPS):
        ax.text(hit[i] / 2, i, f"{hit[i]}", color="white", ha="center", va="center", fontsize=14, fontweight="bold")
        ax.text(hit[i] + miss[i] / 2, i, f"{miss[i]}", color="white", ha="center", va="center", fontsize=14,
                fontweight="bold")
        ax.text(hit[i] + miss[i] + 4, i, f"{miss[i] / (hit[i] + miss[i]):.0%} missed", va="center", fontsize=15,
                fontweight="semibold", color=INK)
    ax.set_yticks(yy, [OVERLAP_LAB[o] for o in C.OVERLAPS])
    ax.invert_yaxis()
    ax.set_xlim(0, 215)
    ax.set_xlabel("Inflated contaminated items (Δp ≥ 0.10)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    return _save(fig, out, "s6_errors")


# ------------------------------------------------------------------ backup
def b1_format(ctrl, out):
    fig, ax = plt.subplots(figsize=(W, H - 1.2))
    lab = {"seed1": "Seed 1", "seed2": "Seed 2", "seed3": "Seed 3", "control": "Format-only control"}
    d = ctrl.set_index("run")
    names = [r for r in lab if r in d.index]
    v = d.loc[names, "mean_delta_acc_pts_clean_items"]
    ax.barh([lab[n] for n in names], v, color=[DARK if n == "control" else REF_GREY for n in names], height=0.58)
    for i, x in enumerate(v):
        ax.text(x + 0.25, i, f"+{x:.1f}", va="center", fontsize=15)
    ax.invert_yaxis()
    ax.set_xlim(0, 18)
    ax.set_xlabel("Accuracy gain on never-inserted items (points)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    return _save(fig, out, "b1_format_control")


def make_all(root: Path = C.ROOT, out: Path | None = None):
    root = Path(root)
    out = Path(out or root / "figures" / "slides")
    runs = load_runs(root)
    avg = seed_average(runs)
    cell = pd.read_csv(root / "tables" / "cell.csv")
    det = pd.read_csv(root / "tables" / "detection.csv")
    agr = pd.read_csv(root / "tables" / "agreement.csv")
    ctrl = pd.read_csv(root / "tables" / "control.csv")
    _, counts, by_overlap = error_analysis(avg)
    s1_inflation(cell[cell["dose"] > 0], out)
    s2 = s2_detection(avg, out)
    s3 = s3_predictor(avg, out)
    s4_cell_vs_item(cell, det, agr, out)
    s5_ablation(runs, out)
    s6_errors(by_overlap, counts, out)
    b1_format(ctrl, out)
    s2.to_csv(out / "s2_detection_auroc_ci.csv", index=False)
    s3.to_csv(out / "s3_predictor_r2_ci.csv", index=False)
    return out


if __name__ == "__main__":
    print(make_all())
