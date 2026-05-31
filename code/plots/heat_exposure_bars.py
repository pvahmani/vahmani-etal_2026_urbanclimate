#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/heat_exposure_bars.py — Daily heat-exposure bar plots.

Figures generated
-----------------
1. Per-factor daily bar plots  (6 figures, one per impact pair)
     3-row layout: ΔT (°C) / Degree-hours (°C·h) / DH per capita (°C·h/person)
     10 bars per row (one per day, Jul 1–10), coloured red/blue by sign.
     File pattern:  bar_plots/heat_exp_{pair_short}.png

2. Summary comparison  (1 figure)
     3-row layout, one row per metric.
     6 grouped bars (one per factor); height = 10-day sum; error bar = day-to-day std.
     File:  bar_plots/heat_exp_summary.png

3. Population-exposure ratio  (1 figure)
     Ratio dh_cap / degree_hours per factor per day.
     Shows whether warming concentrates in high-density areas (ratio > 1).
     File:  bar_plots/heat_exp_ratio.png

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/heat_exposure_bars.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from analysis.compute_heat_metrics import compute_heat_metrics
from plots.plot_utils import apply_rcparams, save_fig, sign_color, pair_label

# ── Metric definitions ─────────────────────────────────────────────────────

METRIC_COLS = ["delta_T_C", "degree_hours_Ch", "total_exposure_pCh"]

# Scale factor for total_exposure axis: display in millions of person·°C·h
_EXP_SCALE  = 1e6
_EXP_UNIT   = "×10⁶ person·°C·h"

METRIC_YLABEL = {
    "delta_T_C":           "Near-Surface Air Temperature Change  [°C]",
    "degree_hours_Ch":     "Cumulative Heat Dose  [°C·h day\u207b\u00b9]",
    "total_exposure_pCh":  f"Population Heat Exposure  [{_EXP_UNIT}]",
}

METRIC_SUBTITLE = {
    "delta_T_C":
        "Daily mean near-surface air temperature change averaged over 14,070 urban LA County cells  (warming intensity)",
    "degree_hours_Ch":
        "Sum of hourly temperature changes over 24 h per grid cell  (heat persistence: total thermal dose per cell)",
    "total_exposure_pCh":
        "Sum of (temperature change x population density) over all urban cells  (total population heat burden)",
}

_SIGN_COLORS = lambda vals: [sign_color(v) for v in vals]


# ── Figure 1: per-factor daily bar plots ──────────────────────────────────

def plot_factor_daily_bars(factor_short: str, df: pd.DataFrame) -> "plt.Figure | None":
    """3-row figure for one factor: daily (Jul 1–10) bars for 3 metrics."""
    fac_df = df[df["pair"] == factor_short].sort_values("day").reset_index(drop=True)
    if len(fac_df) == 0:
        return None

    dates  = fac_df["date_pdt"].tolist()
    n_days = len(dates)
    x      = np.arange(n_days)
    label  = fac_df["pair_label"].iloc[0]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(
        f"Daily Heat Metrics: {label}  |  Urban LA County  |  July 1–10 2018 PDT",
        fontsize=10, fontweight="bold",
    )

    for row, col in enumerate(METRIC_COLS):
        ax    = axes[row]
        raw   = fac_df[col].values.astype(float)
        # Scale total_exposure to millions for readability
        scale = _EXP_SCALE if col == "total_exposure_pCh" else 1.0
        vals  = raw / scale
        bar_colors = _SIGN_COLORS(vals)

        ax.bar(x, vals, color=bar_colors, width=0.65, zorder=2, alpha=0.85)
        ax.axhline(0, color="0.2", lw=0.8, zorder=3)

        ax.set_ylabel(METRIC_YLABEL[col], fontsize=8)
        ax.set_title(METRIC_SUBTITLE[col], fontsize=7, color="0.45", pad=2)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5, symmetric=True))
        ax.grid(axis="y", lw=0.4, color="0.88", zorder=0)
        ax.set_axisbelow(True)

        # Value labels on bars
        y_range = max(np.abs(vals).max(), 1e-6)
        fmt = "{:+.1f}" if col == "total_exposure_pCh" else "{:+.2f}"
        for xi, v in zip(x, vals):
            if np.isfinite(v):
                ax.text(
                    xi, v + np.sign(v) * 0.03 * y_range,
                    fmt.format(v),
                    ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=5.5, color="0.3",
                )

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(dates, fontsize=8)
    axes[-1].set_xlabel("Day (PDT)", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_all_factor_bars(df: pd.DataFrame) -> None:
    """Generate and save per-factor daily bar figures for all 6 factors."""
    for short in config.PAIR_SHORTS:
        print(f"  heat_exp bars: {short} ...", end="", flush=True)
        fig = plot_factor_daily_bars(short, df)
        if fig is None:
            print(" no data — skipped")
            continue
        companion = df[df["pair"] == short].copy()
        fp = save_fig(fig, "bar_plots", f"heat_exp_{short}", companion)
        plt.close(fig)
        print(f" → {fp.name}")


# ── Figure 4: combined all-factors daily bars ──────────────────────────────

def _plot_combined_one_metric(
    df: pd.DataFrame,
    col: str,
    title: str,
) -> plt.Figure:
    """
    One-row combined daily bar chart for a single metric, all 6 factors.
    Includes a secondary right-hand y-axis with daily mean near-surface air
    temperature (Current Urban, 7b) to indicate heatwave timing.
    """
    factors   = config.BAR_FACTOR_ORDER
    n_factors = len(factors)
    n_days    = config.N_DAYS
    bar_w     = 0.12
    offsets   = np.linspace(-(n_factors - 1) / 2,
                             (n_factors - 1) / 2, n_factors) * bar_w

    from datetime import datetime as _dt, timedelta as _td
    day0       = _dt(2018, 7, 1)
    day_labels = [(day0 + _td(days=d)).strftime("%-d %b") for d in range(n_days)]

    scale = _EXP_SCALE if col == "total_exposure_pCh" else 1.0

    fig, ax = plt.subplots(1, 1, figsize=(10, 5.0), constrained_layout=False)
    fig.suptitle(title, fontsize=10, fontweight="bold")

    # ── Factor bars ────────────────────────────────────────────────────────
    for fi, (f, off) in enumerate(zip(factors, offsets)):
        fac_df = df[df["pair"] == f].sort_values("day").reset_index(drop=True)
        if fac_df.empty:
            continue
        x    = np.arange(n_days) + off
        vals = fac_df[col].values.astype(float) / scale
        color = config.FACTOR_COLORS.get(f, "0.5")
        ax.bar(x, vals, width=bar_w, color=color, zorder=2, alpha=0.88,
               label=pair_label(f))

    ax.axhline(0, color="0.3", lw=0.8, zorder=3)
    ax.set_ylabel(METRIC_YLABEL[col], fontsize=9)
    ax.set_title(METRIC_SUBTITLE[col], fontsize=7, color="0.45", pad=3)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5, symmetric=True))
    ax.grid(axis="y", lw=0.4, color="0.88", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xticks(np.arange(n_days))
    ax.set_xticklabels(day_labels, fontsize=8)
    ax.set_xlabel("Date (PDT)", fontsize=9)

    # ── Heatwave reference: T2 daily mean for 7b ───────────────────────────
    abs_hourly_path = config.CSV_DIR / "absolute_hourly_stats.csv"
    t2_daily = None
    if abs_hourly_path.exists():
        abs_h = pd.read_csv(abs_hourly_path)
        t2_7b = abs_h[(abs_h["scenario"] == "7b") & (abs_h["variable"] == "T2")]
        if not t2_7b.empty:
            t2_vals = (
                t2_7b.sort_values("hour_index")["hourly_mean"]
                .values[:config.N_HOURS]
                .astype(float)
            )
            # Daily means: reshape (N_HOURS,) → (N_DAYS, 24), mean over 24 h
            t2_daily_K = t2_vals.reshape(config.N_DAYS, 24).mean(axis=1)
            t2_daily   = t2_daily_K + config.KELVIN_TO_CELSIUS   # K → °C

    ax2 = None
    if t2_daily is not None:
        ax2 = ax.twinx()
        ax2.plot(
            np.arange(n_days), t2_daily,
            color="0.25", lw=1.6, ls="--", marker="o", markersize=4,
            zorder=5, label="Near-Surface Air Temp. (Current Urban)",
        )
        ax2.set_ylabel("Near-Surface Air Temperature  [°C]", fontsize=8, color="0.35")
        ax2.tick_params(labelsize=7, colors="0.35")
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color("0.6")
        ax2.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        ax2.set_ylim(bottom=19.0)

    # ── Combined legend below the plot ────────────────────────────────────
    h_bars, l_bars = ax.get_legend_handles_labels()
    h_ref,  l_ref  = (ax2.get_legend_handles_labels() if ax2 is not None
                      else ([], []))
    all_h = h_bars + h_ref
    all_l = l_bars + l_ref
    if all_h:
        fig.legend(
            all_h, all_l,
            fontsize=7, ncol=min(len(all_h), 4),
            loc="lower center", bbox_to_anchor=(0.5, 0.0),
            framealpha=0.9, borderaxespad=0.3,
            title="Factor / Reference", title_fontsize=7,
        )
    fig.subplots_adjust(bottom=0.20, top=0.88)
    return fig


# ── Figure 2: summary comparison (all factors, 10-day sums) ───────────────

def plot_summary_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    3-row summary figure: 10-day totals for all 6 factors.
    Error bars = standard deviation of daily values (day-to-day variability).
    """
    factors  = config.PAIR_SHORTS
    colors   = [config.FACTOR_COLORS.get(f, "0.5") for f in factors]
    labels   = [pair_label(f) for f in factors]
    x        = np.arange(len(factors))

    # Aggregate per factor
    grouped = {col: {} for col in METRIC_COLS}
    for col in METRIC_COLS:
        for f in factors:
            vals = df.loc[df["pair"] == f, col].values.astype(float)
            grouped[col][f] = (vals.sum(), vals.std())

    fig, axes = plt.subplots(3, 1, figsize=(9, 9))
    fig.suptitle(
        "Heat Metrics: 10-day Total by Factor  |  Urban LA County  |  July 2018",
        fontsize=10, fontweight="bold",
    )

    for row, col in enumerate(METRIC_COLS):
        ax    = axes[row]
        scale = _EXP_SCALE if col == "total_exposure_pCh" else 1.0
        sums  = np.array([grouped[col][f][0] for f in factors]) / scale
        stds  = np.array([grouped[col][f][1] for f in factors]) / scale
        bar_colors = _SIGN_COLORS(sums)

        ax.bar(
            x, sums, yerr=stds, color=bar_colors,
            error_kw={"elinewidth": 0.9, "capsize": 3.5, "ecolor": "0.3"},
            width=0.55, zorder=2, alpha=0.85,
        )
        ax.axhline(0, color="0.2", lw=0.8, zorder=3)

        ax.set_ylabel(METRIC_YLABEL[col], fontsize=8)
        ax.set_title(
            f"10-day total  ±  day-to-day std  |  {METRIC_SUBTITLE[col]}",
            fontsize=7, color="0.45", pad=2,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5, symmetric=True))
        ax.grid(axis="y", lw=0.4, color="0.88", zorder=0)
        ax.set_axisbelow(True)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


# ── Figure 3: population-exposure ratio ───────────────────────────────────

def plot_exposure_ratio(df: pd.DataFrame) -> plt.Figure:
    """
    Ratio dh_cap_Ch / degree_hours_Ch per factor, per day.

    Ratio > 1  → warming concentrated in high-density urban areas
    Ratio = 1  → warming uniform across urban population distribution
    Ratio < 1  → warming more pronounced in low-density / park / industrial zones

    2-row layout:
        Top:    ratio per day (all factors as lines) for factors with total_urb sign
        Bottom: 10-day mean ratio ± std (bar per factor)
    """
    factors = config.PAIR_SHORTS
    colors  = [config.FACTOR_COLORS.get(f, "0.5") for f in factors]
    labels  = [pair_label(f) for f in factors]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    fig.suptitle(
        "Population Exposure Ratio: DH per capita / Degree-hours  |  Urban LA County\n"
        "Ratio > 1 → warming concentrated in high-density areas  "
        "|  Ratio < 1 → warming in low-density areas",
        fontsize=9, fontweight="bold",
    )

    # Top panel: lines per factor over 10 days
    ax0 = axes[0]
    day0   = 1
    n_days = config.N_DAYS
    x_days = np.arange(n_days) + 1

    for f, col, lbl in zip(factors, colors, labels):
        fac_df = df[df["pair"] == f].sort_values("day")
        ratios = fac_df["pop_exposure_ratio"].values.astype(float)
        ax0.plot(x_days, ratios, marker="o", markersize=4, color=col,
                 lw=1.5, label=lbl)

    ax0.axhline(1.0, color="0.3", lw=1.0, ls="--", zorder=0, label="ratio = 1")
    ax0.set_ylabel("DH-cap / DH-uniform  [–]", fontsize=8)
    ax0.set_xlabel("Day of July 2018", fontsize=8)
    ax0.set_xticks(x_days)
    day0_dt = __import__("datetime").datetime(2018, 7, 1)
    datelabels = [
        (__import__("datetime").datetime(2018, 7, 1) +
         __import__("datetime").timedelta(days=d)).strftime("%-d %b")
        for d in range(n_days)
    ]
    ax0.set_xticklabels(datelabels, fontsize=7)
    ax0.legend(fontsize=7, ncol=3, loc="upper right")
    ax0.grid(lw=0.4, color="0.88", zorder=0)
    ax0.set_axisbelow(True)

    # Bottom panel: 10-day mean ratio per factor (bar)
    ax1  = axes[1]
    x    = np.arange(len(factors))
    means, stds = [], []
    for f in factors:
        ratios = df.loc[df["pair"] == f, "pop_exposure_ratio"].dropna().values.astype(float)
        means.append(ratios.mean() if len(ratios) else float("nan"))
        stds.append(ratios.std()  if len(ratios) else float("nan"))

    means = np.array(means)
    stds  = np.array(stds)
    bar_colors = [
        "#D62728" if m > 1.01 else "#1F77B4" if m < 0.99 else "0.5"
        for m in means
    ]
    ax1.bar(x, means, yerr=stds, color=bar_colors,
            error_kw={"elinewidth": 0.9, "capsize": 3.5, "ecolor": "0.3"},
            width=0.55, zorder=2, alpha=0.85)
    ax1.axhline(1.0, color="0.3", lw=1.0, ls="--", zorder=3, label="ratio = 1")
    ax1.set_ylabel("Mean ratio  [–]", fontsize=8)
    ax1.set_title("10-day mean ratio ± daily std  (red = warming hits denser areas)",
                  fontsize=7, color="0.45", pad=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax1.grid(axis="y", lw=0.4, color="0.88", zorder=0)
    ax1.set_axisbelow(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ── Master runner ─────────────────────────────────────────────────────────

def plot_all_heat_exposure(csv_path: Path = None) -> None:
    """
    Generate all heat-exposure figures and save to the session figures folder.

    Parameters
    ----------
    csv_path : path to heat_metrics_daily.csv; computed from scratch if not found.
    """
    apply_rcparams()

    if csv_path is None:
        csv_path = config.CSV_DIR / "heat_metrics_daily.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} rows from {csv_path.name}")
    else:
        print(f"{csv_path.name} not found — computing ...")
        df = compute_heat_metrics()

    # ── Figure 1: per-factor daily bar plots ──────────────
    print("Generating per-factor daily bar plots ...")
    plot_all_factor_bars(df)

    # ── Figure 2: summary comparison ──────────────────────
    print("Generating summary comparison figure ...", end="", flush=True)
    fig2 = plot_summary_comparison(df)
    companion2 = df.copy()
    fp2 = save_fig(fig2, "bar_plots", "heat_exp_summary", companion2)
    plt.close(fig2)
    print(f" → {fp2.name}")

    # ── Figure 3: population-exposure ratio ───────────────
    print("Generating population-exposure ratio figure ...", end="", flush=True)
    fig3 = plot_exposure_ratio(df)
    companion3 = df[["pair", "pair_label", "day", "date_pdt",
                      "degree_hours_Ch", "total_exposure_pCh",
                      "pop_exposure_ratio"]].copy()
    fp3 = save_fig(fig3, "bar_plots", "heat_exp_ratio", companion3)
    plt.close(fig3)
    print(f" → {fp3.name}")

    # ── Figure 4: combined all-factors daily bars (3 separate files) ─────────
    print("Generating combined daily bar figures (one per metric) ...")
    _combined_configs = [
        (
            "delta_T_C",
            "heat_exp_combined_temp",
            "Urban Heat Impact: Near-Surface Air Temperature Change  |  All Factors  |  Urban LA County  |  July 1\u201310 2018 PDT",
        ),
        (
            "degree_hours_Ch",
            "heat_exp_combined_deghours",
            "Urban Heat Impact: Cumulative Heat Dose  |  All Factors  |  Urban LA County  |  July 1\u201310 2018 PDT",
        ),
        (
            "total_exposure_pCh",
            "heat_exp_combined_exposure",
            "Urban Heat Impact: Population Heat Exposure  |  All Factors  |  Urban LA County  |  July 1\u201310 2018 PDT",
        ),
    ]
    for col, stem, title in _combined_configs:
        print(f"  {stem} ...", end="", flush=True)
        fig = _plot_combined_one_metric(df, col, title)
        companion = df[["pair", "pair_label", "day", "date_pdt", col]].copy()
        fp = save_fig(fig, "bar_plots", stem, companion)
        plt.close(fig)
        print(f" → {fp.name}")

    print("Heat exposure plots done.")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_all_heat_exposure()
