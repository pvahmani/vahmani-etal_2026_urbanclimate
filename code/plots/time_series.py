#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/time_series.py — Diurnal impact time series with ±1σ shaded bands.

One figure per variable group; each subplot shows all 6 factors as
coloured lines (spatial mean) with shaded ±1 spatial-std bands.

X-axis: Pacific time (PDT), 0–23 h on July 6 2018.

NOTE (multi-day extension): to produce a mean diurnal cycle across
multiple days, average the hourly_mean and hourly_std arrays across days
before loading them here.  The plotting code below is unchanged — just
update how the hourly stats CSV is generated in compute_impacts.py.

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/time_series.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from plots.plot_utils import (
    apply_rcparams, save_fig, factor_color, var_label, var_units, pair_label, change_label
)


# ── Panel layout ───────────────────────────────────────────────────────────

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


# ── Diurnal (mean 24-h cycle) axes ────────────────────────────────────────

def _plot_one_diurnal(
    ax: plt.Axes,
    var: str,
    diurnal_df: pd.DataFrame,
    show_legend: bool = False,
    abs_df: "pd.DataFrame | None" = None,
) -> None:
    """
    Plot the mean diurnal cycle for all 6 factors on ax.
    Legend is NOT placed here — caller handles figure-level legend placement.
    """
    for short in config.BAR_FACTOR_ORDER:
        subset = diurnal_df[
            (diurnal_df["variable"] == var) & (diurnal_df["pair"] == short)
        ].sort_values("hour_pdt")
        if subset.empty:
            continue
        mean  = subset["diurnal_mean"].values
        std   = subset["diurnal_std"].values
        color = factor_color(short)
        ax.plot(_DIURNAL_HOURS, mean, color=color, lw=1.5, label=pair_label(short), zorder=3)
        ax.fill_between(_DIURNAL_HOURS, mean - std, mean + std,
                        color=color, alpha=0.15, lw=0, zorder=2)

    ax.axhline(0, color="0.4", lw=0.7, ls="--", zorder=1)
    ax.set_xticks(_DIURNAL_XTICKS)
    ax.set_xticklabels(_DIURNAL_XLBLS, fontsize=10, rotation=30, ha="right")
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylabel(change_label(var), fontsize=11)
    ax.set_title(var_label(var), fontsize=13, fontweight="bold", pad=5)
    ax.grid(lw=0.4, color="0.88", zorder=0)
    ax.set_axisbelow(True)

    # Secondary y-axis: 7b absolute diurnal (mean daily cycle)
    if abs_df is not None:
        abs_sub = abs_df[
            (abs_df["variable"] == var) & (abs_df["scenario"] == "7b")
        ].sort_values("hour_pdt")
        if not abs_sub.empty:
            abs_mean = abs_sub["diurnal_mean"].values.astype(float)
            if var in config.KELVIN_VARS:
                abs_mean = abs_mean + config.KELVIN_TO_CELSIUS
            ax2 = ax.twinx()
            ax2.plot(_DIURNAL_HOURS, abs_mean,
                     color="black", lw=1.2, ls="--", zorder=1,
                     label="Baseline: Current Urban")
            ax2.set_ylabel(f"{var_label(var)}  [{var_units(var)}]",
                           fontsize=10, color="0.45")
            ax2.tick_params(labelsize=9, colors="0.45")
            ax2.spines["right"].set_visible(True)
            ax2.spines["right"].set_color("0.6")


def _add_diurnal_legend(fig: plt.Figure, primary_ax: plt.Axes) -> None:
    """
    Collect handles from primary_ax (factor lines) and its twin axis
    (baseline reference), then place a single combined legend below the figure.
    """
    h_main, l_main = primary_ax.get_legend_handles_labels()
    h_twin, l_twin = [], []
    for sibling in primary_ax.get_shared_x_axes().get_siblings(primary_ax):
        if sibling is not primary_ax:
            h_twin, l_twin = sibling.get_legend_handles_labels()
            break
    all_h = h_main + h_twin
    all_l = l_main + l_twin
    if all_h:
        fig.legend(
            all_h, all_l,
            fontsize=10, ncol=min(len(all_h), 4),
            loc="lower center", bbox_to_anchor=(0.5, 0.03),
            framealpha=0.9, borderaxespad=0.3,
        )


# ── Full time-series axes ─────────────────────────────────────────────────

def _plot_one_fullts(
    ax: plt.Axes,
    var: str,
    hourly_df: pd.DataFrame,
    show_legend: bool = False,
    abs_df=None,
) -> None:
    """
    Plot the full N_HOURS time series for all 6 factors on ax.

    X-axis: hour index (0 … N_HOURS-1); tick labels show day boundaries.
    """
    n_hours = config.N_HOURS
    hours   = np.arange(n_hours)

    for short in config.BAR_FACTOR_ORDER:
        subset = hourly_df[
            (hourly_df["variable"] == var) & (hourly_df["pair"] == short)
        ].sort_values("hour_index")
        if subset.empty:
            continue
        mean  = subset["hourly_mean"].values
        std   = subset["hourly_std"].values
        color = factor_color(short)
        ax.plot(hours, mean, color=color, lw=1.0, label=pair_label(short), zorder=3)
        ax.fill_between(hours, mean - std, mean + std,
                        color=color, alpha=0.12, lw=0, zorder=2)

    ax.axhline(0, color="0.4", lw=0.7, ls="--", zorder=1)

    # Day-boundary ticks: one tick at midnight PDT of each day (hour 0, 24, 48 …)
    day_ticks = np.arange(0, n_hours + 1, 24)
    ax.set_xticks(day_ticks)
    # Label as "Jul D" where D = start_day + tick//24
    start_day = config.ANALYSIS_START_UTC.day
    ax.set_xticklabels(
        [f"Jul {start_day + i}" for i in range(len(day_ticks))],
        fontsize=6, rotation=30, ha="right",
    )
    ax.set_xlim(0, n_hours)
    ax.set_ylabel(change_label(var), fontsize=8)
    ax.set_title(var_label(var), fontsize=9, fontweight="bold", pad=4)
    ax.grid(lw=0.4, color="0.88", zorder=0)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(fontsize=7, framealpha=0.85, ncol=1, loc="best")


# ── Group figures ──────────────────────────────────────────────────────────

def _build_group_fig(
    group_name: str,
    var_list: list[str],
    df: pd.DataFrame,
    plot_fn,
    suptitle: str,
    abs_df=None,
) -> "plt.Figure | None":
    available = set(df["variable"].unique())
    var_list  = [v for v in var_list if v in available]
    if not var_list:
        return None
    ncols, pw, ph = _LAYOUT.get(group_name, (3, 4.2, 3.0))
    nrows = (len(var_list) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * pw, nrows * ph + 1.6))
    axes = np.atleast_1d(axes).ravel()
    for i, var in enumerate(var_list):
        plot_fn(axes[i], var, df, show_legend=False, abs_df=abs_df)
    for j in range(len(var_list), len(axes)):
        axes[j].set_visible(False)
    # constrained_layout (set globally by apply_rcparams) overrides subplots_adjust,
    # so disable it and use tight_layout with a rect that reserves space at the bottom
    # for the legend and leaves room at the top for the suptitle.
    fig.set_constrained_layout(False)
    fig.tight_layout(rect=[0, 0.14, 1, 0.91])
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=0.99)
    _add_diurnal_legend(fig, axes[0])
    return fig


# ── All groups — diurnal ──────────────────────────────────────────────────

def plot_all_diurnal(diurnal_csv: Path = None) -> None:
    """
    Generate mean-diurnal-cycle figures (averaged over N_DAYS) for all groups.
    Uses impact_diurnal_stats.csv.
    """
    apply_rcparams()
    if diurnal_csv is None:
        diurnal_csv = config.CSV_DIR / "impact_diurnal_stats.csv"
    diurnal_df = pd.read_csv(diurnal_csv)
    print(f"Loaded {len(diurnal_df)} rows from {diurnal_csv.name}")

    # Load absolute diurnal for 7b reference line
    abs_diurnal_csv = config.CSV_DIR / "absolute_diurnal_stats.csv"
    abs_df = pd.read_csv(abs_diurnal_csv) if abs_diurnal_csv.exists() else None

    start = config.ANALYSIS_START_UTC
    end   = config.ANALYSIS_END_UTC
    period_str = f"{start.strftime('%-d %b')}–{end.strftime('%-d %b %Y')} PDT ({config.N_DAYS}-day mean)"

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        # Variables that get separate figures
        SEPARATE_VARS = {"T2", "TSK"}
        sep_vars   = [v for v in var_list if v in SEPARATE_VARS]
        group_vars = [v for v in var_list if v not in SEPARATE_VARS]

        # One figure per separated variable
        for var in sep_vars:
            print(f"  Diurnal: {var} (separate) ...", end="", flush=True)
            fig, ax = plt.subplots(1, 1, figsize=(7.0, 5.2))
            _plot_one_diurnal(ax, var, diurnal_df, show_legend=False, abs_df=abs_df)
            title = f"Mean Diurnal Impact — {var_label(var)}  |  {period_str}  |  Urban LA County"
            # Disable constrained_layout so tight_layout rect is respected
            fig.set_constrained_layout(False)
            fig.tight_layout(rect=[0, 0.17, 1, 0.90])
            fig.suptitle(title, fontsize=11, fontweight="bold", y=0.99)
            _add_diurnal_legend(fig, ax)
            vdf = diurnal_df[diurnal_df["variable"] == var].copy()
            fp = save_fig(fig, "diurnal", f"diurnal_{var}", vdf)
            plt.close(fig)
            print(f" saved → {fp.name}")

        # Remaining vars as grouped figure
        if group_vars:
            print(f"  Diurnal: {group_name} ...", end="", flush=True)
            fig = _build_group_fig(
                group_name, group_vars, diurnal_df, _plot_one_diurnal,
                f"Mean Diurnal Impact Cycle — {group_name.replace('_',' ').title()}  |  {period_str}  |  Urban LA County",
                abs_df=abs_df,
            )
            if fig is None:
                print(" no data"); continue
            avail = set(diurnal_df["variable"].unique())
            gvars = [v for v in group_vars if v in avail]
            companion_df = diurnal_df[diurnal_df["variable"].isin(gvars)].copy()
            fp = save_fig(fig, "diurnal", f"diurnal_{group_name}", companion_df)
            plt.close(fig)
            print(f" saved → {fp.name}")

    print("Diurnal plots done.")


# ── All groups — full time series ─────────────────────────────────────────

def plot_all_time_series(hourly_csv: Path = None) -> None:
    """
    Generate full N_HOURS time-series figures for all groups.
    Uses impact_hourly_stats.csv.
    """
    apply_rcparams()
    if hourly_csv is None:
        hourly_csv = config.CSV_DIR / "impact_hourly_stats.csv"
    hourly_df = pd.read_csv(hourly_csv)
    print(f"Loaded {len(hourly_df)} rows from {hourly_csv.name}")

    start = config.ANALYSIS_START_UTC
    end   = config.ANALYSIS_END_UTC
    period_str = f"{start.strftime('%-d %b')}–{end.strftime('%-d %b %Y')} PDT"

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        # Variables that get separate figures
        SEPARATE_VARS = {"T2", "TSK"}
        sep_vars   = [v for v in var_list if v in SEPARATE_VARS]
        group_vars = [v for v in var_list if v not in SEPARATE_VARS]

        # One figure per separated variable
        for var in sep_vars:
            print(f"  Full time series: {var} (separate) ...", end="", flush=True)
            fig, ax = plt.subplots(1, 1, figsize=(9.0, 3.8))
            _plot_one_fullts(ax, var, hourly_df, show_legend=True)
            title = f"Hourly Impact — {var_label(var)}  |  {period_str}  |  Urban LA County"
            fig.suptitle(title, fontsize=10, fontweight="bold")
            vdf = hourly_df[hourly_df["variable"] == var].copy()
            fp = save_fig(fig, "time_series", f"timeseries_{var}", vdf)
            plt.close(fig)
            print(f" saved → {fp.name}")

        # Remaining vars as grouped figure
        if group_vars:
            print(f"  Full time series: {group_name} ...", end="", flush=True)
            fig = _build_group_fig(
                group_name, group_vars, hourly_df, _plot_one_fullts,
                f"Hourly Impact Time Series — {group_name.replace('_',' ').title()}  |  {period_str}  |  Urban LA County",
            )
            if fig is None:
                print(" no data"); continue
            avail = set(hourly_df["variable"].unique())
            gvars = [v for v in group_vars if v in avail]
            companion_df = hourly_df[hourly_df["variable"].isin(gvars)].copy()
            fp = save_fig(fig, "time_series", f"timeseries_{group_name}", companion_df)
            plt.close(fig)
            print(f" saved → {fp.name}")

    print("Full time series done.")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_all_time_series()
