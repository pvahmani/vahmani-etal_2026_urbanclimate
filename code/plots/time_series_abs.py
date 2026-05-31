#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/time_series_abs.py — Absolute time series for key scenarios.

Two plot types:
  1. Diurnal (mean cycle):  10-day average over 0–23 h PDT.
                            Reads absolute_diurnal_stats.csv.
                            Output: diurnal_absolute/
  2. Full time series:      All N_HOURS hours (Jul 1–10).
                            Reads absolute_hourly_stats.csv.
                            Output: time_series_absolute/

Each subplot shows one line per scenario (7b / 84 / 7c1 / 7c)
with ±1 spatial-std shaded bands.

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/time_series_abs.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from plots.plot_utils import apply_rcparams, save_fig, var_label, var_units


# ── Layout (same as impact time_series) ────────────────────────────────────
_LAYOUT = {
    "temperature":  (2, 4.2, 3.0),
    "heat_fluxes":  (3, 4.2, 3.0),
    "radiation":    (3, 4.2, 3.0),
    "wind":         (2, 4.2, 3.0),
    "land_surface": (3, 4.2, 3.0),
    "soil":         (2, 4.2, 3.0),
}

_DIURNAL_HOURS  = np.arange(24)
_DIURNAL_XTICKS = np.arange(0, 24, 3)
_DIURNAL_XLBLS  = [config.PDT_HOUR_LABELS[h] for h in _DIURNAL_XTICKS]


# ── Single-axes diurnal plot ───────────────────────────────────────────────

def _plot_one_abs_diurnal(
    ax: plt.Axes,
    var: str,
    diurnal_df: pd.DataFrame,
    show_legend: bool = False,
) -> None:
    """
    Plot the mean diurnal cycle (10-day average) for all 3 abs scenarios on ax.

    Lines = day-averaged spatial mean; shaded band = ±1 spatial std.
    """
    for sc in config.ABS_SCENARIOS:
        subset = diurnal_df[
            (diurnal_df["variable"] == var) & (diurnal_df["scenario"] == sc)
        ].sort_values("hour_pdt")

        if subset.empty:
            continue

        mean  = subset["diurnal_mean"].values
        std   = subset["diurnal_std"].values
        color = config.ABS_SCENARIO_COLORS.get(sc, "black")
        label = config.ABS_SCENARIO_LABELS.get(sc, sc)

        ax.plot(_DIURNAL_HOURS, mean,
                color=color, lw=1.8, label=label, zorder=3)
        ax.fill_between(_DIURNAL_HOURS, mean - std, mean + std,
                        color=color, alpha=0.15, lw=0, zorder=2)

    ax.set_xticks(_DIURNAL_XTICKS)
    ax.set_xticklabels(_DIURNAL_XLBLS, fontsize=7, rotation=30, ha="right")
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylabel(f"[{var_units(var)}]", fontsize=8)
    ax.set_title(var_label(var), fontsize=9, fontweight="bold", pad=4)
    ax.grid(lw=0.4, color="0.88", zorder=0)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(fontsize=7, framealpha=0.88, ncol=1, loc="best")


# ── Group figure ───────────────────────────────────────────────────────────

def _build_abs_fig(
    group_name: str,
    var_list: list,
    df: pd.DataFrame,
    plot_fn,
    suptitle: str,
) -> "plt.Figure | None":
    """Generic multi-panel figure builder; plot_fn(ax, var, df, show_legend)."""
    available = set(df["variable"].unique())
    var_list  = [v for v in var_list if v in available]
    if not var_list:
        return None

    ncols, pw, ph = _LAYOUT.get(group_name, (3, 4.2, 3.0))
    nrows = (len(var_list) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * pw, nrows * ph))
    axes = np.atleast_1d(axes).ravel()

    for i, var in enumerate(var_list):
        plot_fn(axes[i], var, df, show_legend=(i == 0))

    for j in range(len(var_list), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(suptitle, fontsize=10, fontweight="bold")
    return fig


# ── All groups ─────────────────────────────────────────────────────────────

def plot_all_abs_diurnal(diurnal_csv: Path = None) -> None:
    """
    Generate absolute mean-diurnal-cycle figures for all variable groups.
    Uses absolute_diurnal_stats.csv.
    """
    apply_rcparams()

    if diurnal_csv is None:
        diurnal_csv = config.CSV_DIR / "absolute_diurnal_stats.csv"

    diurnal_df = pd.read_csv(diurnal_csv)
    print(f"Loaded {len(diurnal_df)} rows from {diurnal_csv.name}")

    start  = config.ANALYSIS_START_UTC
    end    = config.ANALYSIS_END_UTC
    period = (f"{start.strftime('%-d %b')}–{end.strftime('%-d %b %Y')} PDT"
              f"  |  {config.N_DAYS}-day mean")

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        print(f"  Abs diurnal: {group_name} ...", end="", flush=True)
        fig = _build_abs_fig(
            group_name, var_list, diurnal_df, _plot_one_abs_diurnal,
            f"Absolute Diurnal Cycle — {group_name.replace('_',' ').title()}"
            f"  |  {period}  |  Urban LA County",
        )
        if fig is None:
            print(" no data"); continue

        group_vars   = [v for v in var_list if v in set(diurnal_df["variable"])]
        companion_df = diurnal_df[diurnal_df["variable"].isin(group_vars)].copy()
        fp = save_fig(fig, "diurnal_absolute", f"abs_diurnal_{group_name}", companion_df)
        plt.close(fig)
        print(f" saved → {fp.name}")

    print("Absolute diurnal plots done.")


# ── Full absolute time-series ──────────────────────────────────────────────

def _plot_one_abs_fullts(
    ax: plt.Axes,
    var: str,
    hourly_df: pd.DataFrame,
    show_legend: bool = False,
) -> None:
    """
    Plot the full N_HOURS absolute time series for all ABS scenarios on ax.

    X-axis: hour index 0 … N_HOURS-1; ticks at day boundaries (00:00 PDT).
    Lines = hourly spatial mean; shaded band = ±1 spatial std.
    """
    n_hours = config.N_HOURS
    hours   = np.arange(n_hours)

    for sc in config.ABS_SCENARIOS:
        subset = hourly_df[
            (hourly_df["variable"] == var) & (hourly_df["scenario"] == sc)
        ].sort_values("hour_index")
        if subset.empty:
            continue

        mean  = subset["hourly_mean"].values
        std   = subset["hourly_std"].values
        color = config.ABS_SCENARIO_COLORS.get(sc, "black")
        label = config.ABS_SCENARIO_LABELS.get(sc, sc)

        ax.plot(hours, mean, color=color, lw=1.0, label=label, zorder=3)
        ax.fill_between(hours, mean - std, mean + std,
                        color=color, alpha=0.12, lw=0, zorder=2)

    # Day-boundary ticks: one per midnight PDT (0, 24, 48, …)
    day_ticks = np.arange(0, n_hours + 1, 24)
    start_day = config.ANALYSIS_START_UTC.day
    ax.set_xticks(day_ticks)
    ax.set_xticklabels(
        [f"Jul {start_day + i}" for i in range(len(day_ticks))],
        fontsize=6, rotation=30, ha="right",
    )
    ax.set_xlim(0, n_hours)
    ax.set_ylabel(f"[{var_units(var)}]", fontsize=8)
    ax.set_title(var_label(var), fontsize=9, fontweight="bold", pad=4)
    ax.grid(lw=0.4, color="0.88", zorder=0)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(fontsize=7, framealpha=0.88, ncol=1, loc="best")


def plot_all_abs_time_series(hourly_csv: Path = None) -> None:
    """
    Generate full N_HOURS absolute time-series figures for all variable groups.
    Uses absolute_hourly_stats.csv.
    """
    apply_rcparams()

    if hourly_csv is None:
        hourly_csv = config.CSV_DIR / "absolute_hourly_stats.csv"

    hourly_df = pd.read_csv(hourly_csv)
    print(f"Loaded {len(hourly_df)} rows from {hourly_csv.name}")

    start  = config.ANALYSIS_START_UTC
    end    = config.ANALYSIS_END_UTC
    period = f"{start.strftime('%-d %b')}–{end.strftime('%-d %b %Y')} PDT"

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        print(f"  Abs time series: {group_name} ...", end="", flush=True)
        fig = _build_abs_fig(
            group_name, var_list, hourly_df, _plot_one_abs_fullts,
            f"Absolute Time Series — {group_name.replace('_',' ').title()}"
            f"  |  {period}  |  Urban LA County",
        )
        if fig is None:
            print(" no data"); continue

        group_vars   = [v for v in var_list if v in set(hourly_df["variable"])]
        companion_df = hourly_df[hourly_df["variable"].isin(group_vars)].copy()
        fp = save_fig(fig, "time_series_absolute", f"abs_timeseries_{group_name}", companion_df)
        plt.close(fig)
        print(f" saved → {fp.name}")

    print("Absolute time series done.")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_all_abs_diurnal()
    plot_all_abs_time_series()
