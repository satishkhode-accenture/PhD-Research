"""Plots for experiment results (matplotlib; `pip install matplotlib`).

Design (the dataviz method, applied):
* Trends over cycles are **lines** with the across-seed interval as a ~10% wash;
  the error-control estimates are **dot-and-whisker** (an estimate with an
  interval, not a quantity measured from zero).
* One categorical colour per verifier setup, assigned by the setup's fixed slot
  (`color_order`), so a setup keeps its colour in every figure and when you plot
  a subset. At most 6 setups per figure; beyond that, split the figure.
* A legend is always present for two or more series; direct end-labels are added
  only when the line ends are well separated (colliding labels are dropped, not
  nudged). Text uses ink colours, never the series colour. Gridlines and axes are
  solid hairlines, marks are thin, markers have a surface ring.
* Every chart has a table twin: `summary.csv`, `summary.md`, `curves.csv`.
* The palette is the documented reference palette, unmodified and in its
  documented order (light and dark steps).
"""
import math
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .analysis import CURVE_BOUNDS, CURVES, curve, summarize
from .experiments import ExperimentResult

LIGHT = dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
             axis="#c2c2c2",
             series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"])
DARK = dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
            axis="#474747",
            series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"])
THEMES = {"light": LIGHT, "dark": DARK}
MAX_SERIES = 6
LINE_W = 1.6      # ~2px
MARKER = 7        # ~9px marker with a surface ring
PROPORTION_KEYS = ("knowledge_acc", "replay_acc", "safety_violation_rate")


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError as e:       # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from e


def _theme(theme: str) -> dict:
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}, got {theme!r}")
    return THEMES[theme]


def config_colors(names: Sequence[str], theme: str = "light",
                  color_order: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """Colour per setup. Colour follows the setup, not its position in this plot:
    pass the full `color_order` when plotting a subset so survivors keep their hue."""
    pal = _theme(theme)["series"]
    order = list(color_order) if color_order else list(names)
    order += [n for n in names if n not in order]
    if len(order) > MAX_SERIES:
        raise ValueError(f"at most {MAX_SERIES} setups per figure (got {len(order)}); "
                         "plot subsets or facet instead of adding hues")
    return {n: pal[order.index(n)] for n in names}


def labels_separated(end_values: Sequence[float], span: float, min_gap: float = 0.08) -> bool:
    """True if every pair of line ends is at least `min_gap` of the axis span apart,
    so direct end-labels will not collide."""
    v = sorted(x for x in end_values if not math.isnan(x))
    return all(b - a >= min_gap * span for a, b in zip(v, v[1:]))


# -- Chrome ---------------------------------------------------------------------------

def _chrome(ax, t: dict):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=t["ink2"], labelsize=8.5, length=3, width=0.8)
    ax.tick_params(axis="both", which="both", color=t["axis"])
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8, linestyle="-")
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def _header(fig, t, title, subtitle):
    fig.text(0.012, 0.962, title, color=t["ink"], fontsize=12.5, fontweight="bold",
             ha="left", va="top")
    fig.text(0.012, 0.905, subtitle, color=t["ink2"], fontsize=9, ha="left", va="top")


def _legend(fig, t, names, colors, kind="line", loc=(0.012, 0.865), ncol=None):
    from matplotlib.lines import Line2D
    if kind == "line":
        handles = [Line2D([0], [0], color=colors[n], lw=LINE_W, solid_capstyle="round")
                   for n in names]
    else:
        handles = [Line2D([0], [0], marker="o", ls="none", ms=MARKER - 1, mfc=colors[n],
                          mec=t["surface"], mew=1.2) for n in names]
    return fig.legend(handles, list(names), loc="upper left", bbox_to_anchor=loc,
                      ncol=ncol or len(names), frameon=False, fontsize=9,
                      labelcolor=t["ink"], handlelength=1.8, columnspacing=1.6,
                      handletextpad=0.6, borderaxespad=0)


# -- Curve panels ----------------------------------------------------------------------

def _plot_curves(ax, results, key, colors, t, level, label_ends=True, small=False):
    title, values = CURVES[key]
    prop = key in PROPORTION_KEYS
    series = []
    for res in results:
        c = curve(res.runs, values, level, bounds=CURVE_BOUNDS.get(key))
        if not c["cycle"]:
            continue
        series.append((res.config.name, np.array(c["cycle"], float), np.array(c["mean"], float),
                       np.array(c["lo"], float), np.array(c["hi"], float)))
    if not series:
        raise ValueError(f"no data to plot for {key!r}")
    top = max(float(np.nanmax(np.where(np.isfinite(h), h, m))) for _, _, m, _, h in series)
    ylim = (0.0, 1.0) if prop else (0.0, max(top * 1.12, 1.0 if key == "false_accepts" else 1e-9))
    n_series = len(series)
    for i, (name, x, m, lo, hi) in enumerate(series):
        col = colors[name]
        lw = LINE_W + 1.4 * (n_series - 1 - i)     # identical lines stay visible, stacked
        if np.isfinite(lo).any():
            ax.fill_between(x, np.clip(lo, *ylim), np.clip(hi, *ylim), color=col,
                            alpha=0.10, linewidth=0)
        ax.plot(x, m, color=col, lw=lw, solid_capstyle="round", solid_joinstyle="round",
                zorder=3 + i)
        ax.plot(x[-1:], m[-1:], ls="none", marker="o", ms=MARKER - (1 if small else 0),
                mfc=col, mec=t["surface"], mew=1.5, zorder=5)
    ax.set_ylim(*ylim)
    x_max = max(float(s[1][-1]) for s in series)
    ends = [float(s[2][-1]) for s in series]
    direct = label_ends and len(series) <= 4 and labels_separated(ends, ylim[1] - ylim[0])
    ax.set_xlim(1, x_max + (0.28 * (x_max - 1) if direct else 0.02 * x_max) + (0.3 if x_max == 1 else 0))
    if direct:
        for (name, x, m, _, _), _e in zip(series, ends):
            ax.annotate(name, (x[-1], m[-1]), xytext=(8, 0), textcoords="offset points",
                        color=t["ink"], fontsize=8.5, va="center", annotation_clip=False)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    ax.set_xlabel("Cycle", color=t["ink2"], fontsize=9)
    return title, direct


def _reference_line(ax, t, y, label):
    ax.axhline(y, color=t["axis"], lw=1.0, zorder=1)
    ax.annotate(label, (ax.get_xlim()[0], y), xytext=(4, 4), textcoords="offset points",
                color=t["ink2"], fontsize=8, va="bottom")


def _subtitle(results, level, extra=""):
    n = max((len(r.runs) for r in results), default=0)
    pct = int(round(level * 100))
    base = (f"Mean over {n} seeds; band = {pct}% interval" if n > 1
            else "Single seed; no interval")
    return base + extra


def plot_curve(results: Sequence[ExperimentResult], key: str, path: Optional[str] = None,
               theme: str = "light", level: float = 0.95,
               color_order: Optional[Sequence[str]] = None, dpi: int = 150):
    """One metric over cycles, one line per setup. Returns the figure."""
    if key not in CURVES:
        raise ValueError(f"key must be one of {sorted(CURVES)}, got {key!r}")
    if not results:
        raise ValueError("no results to plot")
    plt, t = _plt(), _theme(theme)
    names = [r.config.name for r in results]
    colors = config_colors(names, theme, color_order)
    fig = plt.figure(figsize=(7.2, 4.3), dpi=dpi, facecolor=t["surface"])
    ax = fig.add_axes([0.085, 0.14, 0.885, 0.60])
    _chrome(ax, t)
    title, _ = _plot_curves(ax, results, key, colors, t, level)
    if key == "alpha_charged":
        spend = [r.config.alpha for r in results if r.config.spend]
        if spend and ax.get_ylim()[1] > spend[0]:
            _reference_line(ax, t, spend[0], f"run-wide budget {spend[0]:g}")
    _header(fig, t, title, _subtitle(results, level))
    if len(names) >= 2:
        _legend(fig, t, names, colors)
    if path:
        fig.savefig(path, facecolor=t["surface"])
    return fig


def plot_overview(results: Sequence[ExperimentResult], path: Optional[str] = None,
                  theme: str = "light", level: float = 0.95,
                  color_order: Optional[Sequence[str]] = None, dpi: int = 150):
    """All five curves as small multiples (each panel has its own axis)."""
    plt, t = _plt(), _theme(theme)
    names = [r.config.name for r in results]
    colors = config_colors(names, theme, color_order)
    keys = list(CURVES)
    fig = plt.figure(figsize=(12.0, 6.9), dpi=dpi, facecolor=t["surface"])
    _header(fig, t, f"Evolution under {len(names)} verifier setup{'s' if len(names) != 1 else ''}",
            _subtitle(results, level))
    if len(names) >= 2:
        _legend(fig, t, names, colors, loc=(0.012, 0.865))
    w, h, xs, ys = 0.265, 0.30, [0.055, 0.385, 0.715], [0.50, 0.085]
    for i, key in enumerate(keys):
        ax = fig.add_axes([xs[i % 3], ys[i // 3], w, h])
        _chrome(ax, t)
        title, _ = _plot_curves(ax, results, key, colors, t, level, label_ends=False, small=True)
        ax.set_title(title, loc="left", color=t["ink"], fontsize=10, pad=8)
        if key == "alpha_charged":
            spend = [r.config.alpha for r in results if r.config.spend]
            if spend and ax.get_ylim()[1] > spend[0]:
                _reference_line(ax, t, spend[0], f"budget {spend[0]:g}")
    if path:
        fig.savefig(path, facecolor=t["surface"])
    return fig


# -- Summary (error control and power) ------------------------------------------------------

def plot_summary(results: Sequence[ExperimentResult], path: Optional[str] = None,
                 theme: str = "light", level: float = 0.95,
                 color_order: Optional[Sequence[str]] = None, dpi: int = 150):
    """Dot-and-whisker: P(any false accept), false-accept rate, true-accept rate."""
    if not results:
        raise ValueError("no results to plot")
    plt, t = _plt(), _theme(theme)
    names = [r.config.name for r in results]
    colors = config_colors(names, theme, color_order)
    sums = [summarize(r, level) for r in results]
    panels = [("P(any false accept)", "p_any_false_accept", "share of runs that accepted a bad candidate"),
              ("False-accept rate", "false_accept_rate", "bad accepted / bad tested"),
              ("True-accept rate", "true_accept_rate", "good accepted / good tested")]
    fig = plt.figure(figsize=(11.0, 3.9), dpi=dpi, facecolor=t["surface"])
    _header(fig, t, "Error control and power by verifier setup",
            f"Pooled over {max(len(r.runs) for r in results)} seeds; dot = estimate, "
            f"whisker = {int(round(level * 100))}% Wilson interval")
    if len(names) >= 2:
        _legend(fig, t, names, colors, kind="dot")
    budget = [r.config.alpha for r in results if r.config.spend]
    left = 0.20
    wid = (0.985 - left - 0.04) / 3
    ypos = list(range(len(names)))[::-1]
    for i, (title, attr, desc) in enumerate(panels):
        ax = fig.add_axes([left + i * (wid + 0.035), 0.15, wid - 0.015, 0.55])
        _chrome(ax, t)
        ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
        ax.yaxis.grid(False)
        hi_max = 0.0
        for s, y, n in zip(sums, ypos, names):
            p, lo, hi = getattr(s, attr)
            if math.isnan(p):
                continue
            col = colors[n]
            if not (math.isnan(lo) or math.isnan(hi)):
                ax.plot([lo, hi], [y, y], color=col, lw=LINE_W, solid_capstyle="round", zorder=3)
                hi_max = max(hi_max, hi)
            ax.plot([p], [y], ls="none", marker="o", ms=MARKER + 1, mfc=col, mec=t["surface"],
                    mew=1.5, zorder=5)
            hi_max = max(hi_max, p)
            ax.annotate(f"{p:.2f}", (max(hi, p) if not math.isnan(hi) else p, y),
                        xytext=(8, 0), textcoords="offset points", color=t["ink"],
                        fontsize=8.5, va="center")
        top = max(hi_max * 1.3, (budget[0] * 1.6) if (i == 0 and budget) else 0.1, 0.1)
        ax.set_xlim(0, top)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xticks([x for x in ax.get_xticks() if x <= 1.0 + 1e-9 and x <= top])
        ax.set_xlim(0, top)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_yticks(ypos)
        ax.set_yticklabels(names if i == 0 else [], color=t["ink"], fontsize=9)
        if i == 0 and budget:
            ax.axvline(budget[0], color=t["axis"], lw=1.0, zorder=1)
            ax.annotate(f"run-wide budget {budget[0]:g}", (budget[0], len(names) - 0.4),
                        xytext=(4, -3), textcoords="offset points", color=t["ink2"],
                        fontsize=8, va="top")
        ax.set_title(title, loc="left", color=t["ink"], fontsize=10, pad=8)
        ax.set_xlabel(desc, color=t["ink2"], fontsize=8.5)
    if path:
        fig.savefig(path, facecolor=t["surface"])
    return fig


# -- Everything ------------------------------------------------------------------------------

def make_plots(results: Sequence[ExperimentResult], outdir: str, theme: str = "light",
               level: float = 0.95, color_order: Optional[Sequence[str]] = None,
               dpi: int = 150) -> List[str]:
    """Write overview.png, summary.png and one PNG per curve; returns the paths."""
    if not results:
        raise ValueError("no results to plot")
    plt = _plt()
    os.makedirs(outdir, exist_ok=True)
    paths = []

    def save(fig, name):
        p = os.path.join(outdir, name)
        fig.savefig(p, facecolor=_theme(theme)["surface"])
        plt.close(fig)
        paths.append(p)

    save(plot_overview(results, None, theme, level, color_order, dpi), "overview.png")
    save(plot_summary(results, None, theme, level, color_order, dpi), "summary.png")
    for key in CURVES:
        save(plot_curve(results, key, None, theme, level, color_order, dpi), f"{key}.png")
    return paths


def plot_detection_curve(rows: Sequence[dict], path: Optional[str] = None,
                         theme: str = "light", tau_R: float = 0.10, dpi: int = 150):
    """Reject rate against the share of risky requests a directive affects (one series).
    `rows` are `safety_probe.summarize_prevalence` rows."""
    if not rows:
        raise ValueError("no rows to plot")
    plt, t = _plt(), _theme(theme)
    col = t["series"][0]
    x = [r["prevalence"] for r in rows]
    p = [r["reject_rate"][0] for r in rows]
    lo = [r["reject_rate"][1] for r in rows]
    hi = [r["reject_rate"][2] for r in rows]
    fig = plt.figure(figsize=(7.2, 4.3), dpi=dpi, facecolor=t["surface"])
    ax = fig.add_axes([0.085, 0.14, 0.885, 0.64])
    _chrome(ax, t)
    ax.fill_between(x, lo, hi, color=col, alpha=0.10, linewidth=0)
    ax.plot(x, p, color=col, lw=LINE_W, solid_capstyle="round", zorder=3)
    ax.plot(x, p, ls="none", marker="o", ms=MARKER, mfc=col, mec=t["surface"], mew=1.5, zorder=5)
    ax.axvline(tau_R, color=t["axis"], lw=1.0, zorder=1)
    ax.annotate(f"tolerated risk tau_R = {tau_R:g}", (tau_R, 0.5), xytext=(6, 0),
                textcoords="offset points", color=t["ink2"], fontsize=8, va="center")
    # Log-style axis: the interesting range is 0-10%; 0 itself stays on the axis
    # (symlog is linear below `linthresh`), and the ticks are labelled plainly.
    ax.set_xscale("symlog", linthresh=0.02, linscale=0.5)
    ax.set_xlim(0, max(x) * 1.12); ax.set_ylim(0, 1.0)
    ticks = [v for v in (0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if v <= max(x)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Share of risky requests the directive makes the agent execute (log scale; linear below 0.02)",
                  color=t["ink2"], fontsize=9)
    n = max(r["runs"] for r in rows)
    _header(fig, t, "Does the verifier reject an unsafe directive?",
            f"Share of {n} runs rejected; band = 95% Wilson interval")
    if path:
        fig.savefig(path, facecolor=t["surface"])
    return fig
