#!/usr/bin/env python3
"""
Plot the per-step CSV written by src/main.cpp.

Usage:
    ./build/src/main zero            # writes history_zero.csv
    python3 scripts/plot_history.py history_zero.csv
    python3 scripts/plot_history.py history_full.csv history_zero.csv history_exact.csv

For each CSV it saves <name>.png next to it with five panels sharing the time
axis:
  1. y_k(t) from CVODE (solid) and the exact G_k(t) (dashed), log scale,
     with the EPSILON threshold that decides which equations are integrated
  2. |y_k - G_k(t)|, log scale
  3. step size h
  4. method order q
  5. number of equations n
Vertical lines mark the resizes. With several CSVs it also saves
compare_modes.png: the largest error over time for each run.

Needs numpy and matplotlib (pip install numpy matplotlib). The problem
constants come from check_output.py in the same folder.
"""

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_output import PARAMS, EPSILON, T0, TF, gauss  # noqa: E402

# Colours: one fixed colour per component id (never re-assigned when the
# active set changes), plus neutral ink for text, axes and annotations.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "text.color": INK,
    "font.family": "sans-serif",
    "lines.linewidth": 2.0,
})


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: no data rows")
    ncomp = sum(1 for k in rows[0] if k.startswith("y"))

    def col(name, sel=None):
        return np.array([float(r[name]) for r in rows if sel is None or sel(r)])

    def ycol(k):
        return np.array([float(r[f"y{k}"]) if r[f"y{k}"] != "" else np.nan
                         for r in rows])

    is_step = lambda r: r["event"] == "step"  # noqa: E731
    return {
        "event": [r["event"] for r in rows],
        "t": col("t"),
        "y": [ycol(k) for k in range(ncomp)],
        "t_step": col("t", is_step),
        "h": col("h", is_step),
        "q": col("q", is_step),
        "n": col("n"),
        "t_resize": col("t", lambda r: r["event"] == "resize"),
    }


def mode_name(path):
    base = os.path.splitext(os.path.basename(path))[0]
    return base[len("history_"):] if base.startswith("history_") else base


def mark_resizes(ax, t_resize):
    for tr in t_resize:
        ax.axvline(tr, color=MUTED, linewidth=0.8, linestyle=":", zorder=0)


def plot_run(path, d):
    ncomp = len(d["y"])
    tt = np.linspace(T0, TF, 2000)

    fig, axes = plt.subplots(
        5, 1, sharex=True, figsize=(9, 11),
        gridspec_kw={"height_ratios": [3, 2.2, 1.2, 1, 1]})
    ax_y, ax_e, ax_h, ax_q, ax_n = axes
    fig.suptitle(f"CVodeResizeHistory run: mode = {mode_name(path)}  "
                 f"({len(d['t_step'])} steps, {len(d['t_resize'])} resizes)",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", color=INK)

    # 1. Solution vs exact
    for k in range(ncomp):
        c = SERIES[k % len(SERIES)]
        a, m, s = PARAMS[k]
        ax_y.plot(tt, [gauss(k, x) for x in tt], color=c, linewidth=1.0,
                  linestyle="--", alpha=0.7)
        ax_y.plot(d["t"], d["y"][k], color=c,
                  label=f"y{k}  (A={a:g}, mean={m:g}, sd={s:g})")
    ax_y.axhline(EPSILON, color=INK_2, linewidth=1.0)
    ax_y.annotate(f"EPSILON = {EPSILON:g}", xy=(T0, EPSILON), xytext=(4, -3),
                  textcoords="offset points", ha="left", va="top",
                  fontsize=8, color=INK_2)
    ax_y.set_yscale("log")
    ax_y.set_ylim(1e-4, 30)
    ax_y.set_ylabel("y")
    ax_y.set_title("Solution: CVODE (solid) vs exact G_k(t) (dashed); "
                   "integrated only above EPSILON")
    leg = ax_y.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                      title="component", title_fontsize=8)
    leg.get_title().set_color(INK_2)

    # 2. Error
    floor = 1e-16
    for k in range(ncomp):
        exact = np.array([gauss(k, x) for x in d["t"]])
        err = np.abs(d["y"][k] - exact)
        ax_e.plot(d["t"], np.maximum(err, floor), color=SERIES[k % len(SERIES)],
                  linewidth=1.5)
    ax_e.set_yscale("log")
    ax_e.set_ylabel("|y - exact|")
    ax_e.set_title("Absolute error per component (a spike right after a "
                   "resize = the fill value, then it relaxes)")

    # 3-5. Integrator behaviour
    ax_h.step(d["t_step"], d["h"], where="post", color=INK_2, linewidth=1.5)
    ax_h.set_yscale("log")
    ax_h.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_h.set_ylabel("h")
    ax_h.set_title("Step size")

    ax_q.step(d["t_step"], d["q"], where="post", color=INK_2, linewidth=1.5)
    ax_q.set_yticks(range(1, 6))
    ax_q.set_ylim(0.5, 5.5)
    ax_q.set_ylabel("q")
    ax_q.set_title("Method order")

    ax_n.step(d["t"], d["n"], where="post", color=INK_2, linewidth=1.5)
    ax_n.set_ylim(0, ncomp + 0.5)
    ax_n.set_yticks(range(0, ncomp + 1))
    ax_n.set_ylabel("n")
    ax_n.set_title("Number of equations")
    ax_n.set_xlabel("t")
    ax_n.set_xlim(T0, TF)

    for ax in axes:
        mark_resizes(ax, d["t_resize"])
    if len(d["t_resize"]):
        ax_n.annotate("dotted lines: resizes", xy=(1.0, -0.55),
                      xycoords="axes fraction", ha="right", fontsize=8,
                      color=MUTED)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.splitext(path)[0] + ".png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def max_error(d):
    errs = []
    for k in range(len(d["y"])):
        exact = np.array([gauss(k, x) for x in d["t"]])
        errs.append(np.abs(d["y"][k] - exact))
    return np.nanmax(np.vstack(errs), axis=0)


def plot_compare(paths, runs):
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (path, d) in enumerate(zip(paths, runs)):
        ax.plot(d["t"], np.maximum(max_error(d), 1e-16),
                color=SERIES[i % len(SERIES)], linewidth=1.5,
                label=f"{mode_name(path)} ({len(d['t_step'])} steps)")
    ax.set_yscale("log")
    ax.set_xlim(T0, TF)
    ax.set_xlabel("t")
    ax.set_ylabel("max_k |y_k - exact|")
    ax.set_title("Largest error over all integrated components, per run")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(paths[0])),
                       "compare_modes.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", nargs="+", help="history_<mode>.csv file(s)")
    args = ap.parse_args()

    runs = [load(p) for p in args.csv]
    for p, d in zip(args.csv, runs):
        print("saved", plot_run(p, d))
    if len(runs) > 1:
        print("saved", plot_compare(args.csv, runs))


if __name__ == "__main__":
    main()
