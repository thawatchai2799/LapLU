#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_fig11.py
==============
Rebuild Figure 11 of the LapLU manuscript:

    "Gradient-matching (Sobolev) error by activation at lambda = 1,
     ordered by smoothness class (20 seeds)."

    (a) convergence on the 2-D target  (median over seeds, log scale)
    (b) final gradient-matching MSE for the three targets (mean +/- std, log scale)

INPUTS  (both produced by scripts/LapLU_DoubleBackprop_Sobolev.py at --lam 1.0)
-------
  history_long.csv   columns: task, activation, seed, step, train_loss, val_mse, grad_mse
                     -> panel (a)
  raw_results.csv    columns: task, activation, seed, val_mse, grad_mse, total_loss, seconds
                     -> panel (b)
                     The published file repo/results/sobolev_lambda1_20seeds.csv has the
                     same columns plus a leading "lambda" column and also works.

OUTPUT
------
  figure11_sobolev_main.png   and   figure11_sobolev_main.pdf   at --dpi (default 600)

USAGE (Windows or Linux; paths with spaces must be quoted)
------------------------------------------------------------------
  python build_fig11.py ^
      --history results_doublebackprop_sobolev/history_long.csv ^
      --results results_doublebackprop_sobolev/raw_results.csv ^
      --outdir  figures

  # panel (b) only, straight from the published summary CSV:
  python build_fig11.py --results repo/results/sobolev_lambda1_20seeds.csv --outdir figures

TO CHANGE THE RectLU LEGEND LABEL  (no code editing needed):
  python build_fig11.py ... --label-rectlu "RectLU (m=10, C1)"

Requires: matplotlib, numpy, pandas
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1.  STYLE  (matches the published figure)
# ---------------------------------------------------------------------------
# Series colors, sampled from the published PNG. Do not change these if you want
# the rebuilt figure to match the one in the manuscript.
COLORS = {
    "laplu":     "#534AB7",
    "gelu":      "#BA7517",
    "swish":     "#1D9E75",
    "elu":       "#888780",
    "rectlum10": "#C77DB0",
    "relu":      "#A32D2D",
}

# Plot order: by smoothness class, C-infinity / C2 first, C0 last.
ORDER = ["laplu", "gelu", "swish", "elu", "rectlum10", "relu"]

# Default legend labels. "rectlum10" is overridden by --label-rectlu.
# Non-ASCII glyphs are written as \u escapes so the source file stays pure ASCII.
LABELS = {
    "laplu":     "LapLU (C\u00b2)",          # C2
    "gelu":      "GELU (C^\u221e)",          # C^inf
    "swish":     "Swish (C^\u221e)",         # C^inf
    "elu":       "ELU (C\u00b9)",            # C1
    "rectlum10": "RectLU (C\u00b9)",   # RectLU (m = 10), C1; defined in Appendix B of the paper
    "relu":      "ReLU (C\u2070)",           # C0
}

# Panel (b) x-axis group labels, in plotting order.
TASKS = ["sin1d", "gauss1d", "sincos2d"]
TASK_LABELS = {
    "sin1d":    "sin(3x) 1-D",
    "gauss1d":  "exp(-x\u00b2) 1-D",
    "sincos2d": "sin2x\u00b7cos2y 2-D",
}

# Panel (a) shows the hardest target.
PANEL_A_TASK = "sincos2d"

RC = {
    "font.family":      "serif",
    "font.size":         9,
    "axes.titlesize":   11,
    "axes.labelsize":   10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   7,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.8,
    "lines.linewidth":   1.5,
    "figure.autolayout": False,
}

FIGSIZE = (10.46, 3.57)     # inches; 600 dpi -> 6276 x 2142 px, as published

# Axis limits of the published figure. Set to None to let matplotlib autoscale.
PANEL_A_YLIM = (3.4e-5, 3.5e0)
PANEL_B_YLIM = (9.1e-8, 1.23e0)

BAR_WIDTH = 0.13            # 6 adjacent bars per group


# ---------------------------------------------------------------------------
# 2.  DATA LOADING
# ---------------------------------------------------------------------------
def _require(path, what):
    if path is None:
        return None
    if not os.path.isfile(path):
        sys.exit("ERROR: %s not found: %s" % (what, path))
    return path


def load_results(path):
    """Final per-seed grad_mse -> panel (b)."""
    df = pd.read_csv(path)
    need = {"task", "activation", "seed", "grad_mse"}
    missing = need - set(df.columns)
    if missing:
        sys.exit("ERROR: %s is missing column(s): %s" % (path, sorted(missing)))
    # A multi-lambda file (e.g. a concatenation) must be narrowed to lambda = 1.
    if "lambda" in df.columns:
        lams = sorted(df["lambda"].unique())
        if len(lams) > 1:
            print("NOTE: %s holds lambda in %s; keeping lambda = 1.0" % (path, lams))
            df = df[np.isclose(df["lambda"], 1.0)]
    return df


def load_history(path):
    """Per-step grad_mse -> panel (a)."""
    df = pd.read_csv(path)
    need = {"task", "activation", "seed", "step", "grad_mse"}
    missing = need - set(df.columns)
    if missing:
        sys.exit("ERROR: %s is missing column(s): %s" % (path, sorted(missing)))
    return df


# ---------------------------------------------------------------------------
# 3.  PANEL (a)  -- convergence on the 2-D target
# ---------------------------------------------------------------------------
def panel_a(ax, hist, labels, task=PANEL_A_TASK):
    sub = hist[hist["task"] == task]
    if sub.empty:
        sys.exit("ERROR: no rows with task == %r in the history file." % task)

    n_seeds = sub["seed"].nunique()
    for act in ORDER:
        s = sub[sub["activation"] == act]
        if s.empty:
            print("WARNING: activation %r absent from history; skipping in panel (a)" % act)
            continue
        med = s.groupby("step")["grad_mse"].median().sort_index()
        # grad_mse is stored rounded to 6 decimals, so late steps can round to 0.
        # A zero cannot be drawn on a log axis; drop those points rather than
        # clamping them, which would invent a floor that is not in the data.
        med = med[med > 0]
        ax.plot(med.index.values, med.values,
                color=COLORS[act], label=labels[act], zorder=3)

    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("gradient-matching MSE (median)")
    ax.set_title("(a) convergence on the 2-D target")
    if PANEL_A_YLIM:
        ax.set_ylim(*PANEL_A_YLIM)

    # Callout on the flat ReLU trace. Coordinates are in data units, so they
    # follow the axes if you change the limits above.
    ax.annotate(
        "ReLU stuck (f''=0 a.e.)",
        xy=(2340, 6.9e-2), xytext=(2650, 1.2e-2),
        color=COLORS["relu"], fontsize=8,
        arrowprops=dict(arrowstyle="->", color=COLORS["relu"], lw=1.0),
        zorder=4,
    )

    ax.legend(loc="upper right", frameon=False)
    return n_seeds


# ---------------------------------------------------------------------------
# 4.  PANEL (b)  -- final grad-MSE, three targets
# ---------------------------------------------------------------------------
def panel_b(ax, res, labels):
    tasks = [t for t in TASKS if t in set(res["task"])]
    if not tasks:
        sys.exit("ERROR: none of %s found in the results file." % TASKS)

    x = np.arange(len(tasks), dtype=float)
    n_seeds = int(res.groupby(["task", "activation"])["seed"].nunique().max())

    for i, act in enumerate(ORDER):
        means, errs = [], []
        for t in tasks:
            v = res[(res["task"] == t) & (res["activation"] == act)]["grad_mse"].to_numpy(float)
            if v.size == 0:
                means.append(np.nan)
                errs.append(np.nan)
                continue
            means.append(v.mean())
            # Sample standard deviation (ddof = 1), i.e. pandas' default.
            errs.append(v.std(ddof=1) if v.size > 1 else 0.0)
        ax.bar(x + (i - 2.5) * BAR_WIDTH, means, BAR_WIDTH,
               yerr=errs, color=COLORS[act], label=labels[act],
               error_kw=dict(ecolor="black", elinewidth=0.9, capsize=2.0,
                             capthick=0.9),
               zorder=3)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS.get(t, t) for t in tasks])
    ax.set_ylabel("final gradient-matching MSE")
    # The two-column legend is parked between the title and the axes, so the
    # title needs a large pad to clear it.
    ax.set_title("(b) final grad-MSE (%d seeds, log scale)" % n_seeds, pad=65)
    if PANEL_B_YLIM:
        ax.set_ylim(*PANEL_B_YLIM)

    # Legend above the axes, two columns, filled column-major:
    #   col 1 = LapLU / GELU / Swish,  col 2 = ELU / RectLU / ReLU
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.226, 1.017),
              frameon=False, handlelength=1.6, columnspacing=1.4,
              handletextpad=0.6)
    return n_seeds


# ---------------------------------------------------------------------------
# 5.  MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Rebuild Figure 11 (Sobolev gradient matching) of the LapLU paper.")
    ap.add_argument("--history", default="results_doublebackprop_sobolev/history_long.csv",
                    help="history_long.csv from the lambda = 1 Sobolev run (panel a)")
    ap.add_argument("--results", default="results_doublebackprop_sobolev/raw_results.csv",
                    help="raw_results.csv (or sobolev_lambda1_20seeds.csv) (panel b)")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--stem", default="figure11_sobolev_main",
                    help="output file name without extension")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--label-rectlu", default=LABELS["rectlum10"],
                    help="legend text for the RectLU series "
                         "(default: %r)" % LABELS["rectlum10"])
    ap.add_argument("--panel-a-task", default=PANEL_A_TASK, choices=TASKS,
                    help="which target panel (a) shows")
    ap.add_argument("--no-pdf", action="store_true", help="write only the PNG")
    args = ap.parse_args()

    labels = dict(LABELS)
    labels["rectlum10"] = args.label_rectlu

    _require(args.results, "results file")
    res = load_results(args.results)

    have_history = os.path.isfile(args.history)
    if not have_history:
        print("WARNING: history file not found (%s)." % args.history)
        print("         Panel (a) needs it. Writing panel (b) only.")

    os.makedirs(args.outdir, exist_ok=True)

    with plt.rc_context(RC):
        if have_history:
            fig, (axA, axB) = plt.subplots(1, 2, figsize=FIGSIZE)
            panel_a(axA, load_history(args.history), labels, task=args.panel_a_task)
        else:
            fig, axB = plt.subplots(1, 1, figsize=(FIGSIZE[0] / 2, FIGSIZE[1]))
        panel_b(axB, res, labels)

        fig.tight_layout()
        png = os.path.join(args.outdir, args.stem + ".png")
        fig.savefig(png, dpi=args.dpi, bbox_inches=None)
        print("wrote", png)
        if not args.no_pdf:
            pdf = os.path.join(args.outdir, args.stem + ".pdf")
            # Keep the text as text in the PDF (IEEE prefers vector figures).
            fig.savefig(pdf, dpi=args.dpi)
            print("wrote", pdf)
        plt.close(fig)


if __name__ == "__main__":
    main()
