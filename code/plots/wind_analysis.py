#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/wind_analysis.py — Wind direction roses and speed impact figures.

Two separate figures:

  1. wind_daily_roses.png  — 10 polar panels in one row (one per day),
     each showing the mean diurnal wind-direction distribution for that day
     (7b Current Urban, urban LA County spatial mean).

  2. wind_speed_impact.png — Grouped bar chart of daily ΔWSPD for all 6
     factors, one cluster per day, with 7b mean wind speed overlaid on a
     twin right axis.

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/wind_analysis.py
"""

import sys
from pathlib import Path
from datetime import datetime as _dt, timedelta as _td

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from plots.plot_utils import apply_rcparams, save_fig, pair_label


def _wind_direction_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Meteorological wind direction (degrees FROM which wind blows).
    0° = from North, clockwise; 90° = from East.
    """
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


def _draw_rose(ax: plt.Axes, wd_hours: np.ndarray, n_bins: int = 16,
               color: str = "#2980B9") -> None:
    """Draw a wind-frequency rose on a polar axes."""
    bin_edges  = np.linspace(0, 360, n_bins + 1)
    counts, _  = np.histogram(wd_hours, bins=bin_edges)
    freq       = counts / counts.sum() if counts.sum() > 0 else counts

    theta = np.deg2rad(np.linspace(0, 360, n_bins, endpoint=False))
    width = 2 * np.pi / n_bins * 0.82

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.bar(theta, freq, width=width, bottom=0,
           color=color, alpha=0.75, edgecolor="white", lw=0.3)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontsize=14)
    ax.tick_params(axis="y", labelsize=10)
    # Show only the outermost radial ring label; suppress inner ones
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(
            lambda x, pos: f"{x:.0%}" if pos == len(ax.get_yticks()) - 1 else ""
        )
    )


# ── Figure 1: 10 daily wind roses ─────────────────────────────────────────

def plot_wind_daily_roses(abs_hourly_path: Path = None) -> None:
    """
    One polar subplot per day (10 panels in a row).
    Each panel: 24-hourly wind directions for that day from 7b urban mean.
    """
    apply_rcparams()

    if abs_hourly_path is None:
        abs_hourly_path = config.CSV_DIR / "absolute_hourly_stats.csv"

    if not abs_hourly_path.exists():
        print("  [wind_roses] absolute_hourly_stats.csv not found — skipping")
        return

    ah   = pd.read_csv(abs_hourly_path)
    u_7b = (ah[(ah["scenario"] == "7b") & (ah["variable"] == "U10")]
            .sort_values("hour_index")["hourly_mean"].values[:config.N_HOURS])
    v_7b = (ah[(ah["scenario"] == "7b") & (ah["variable"] == "V10")]
            .sort_values("hour_index")["hourly_mean"].values[:config.N_HOURS])

    wd_all = _wind_direction_deg(u_7b, v_7b)          # (N_HOURS,)
    wd_by_day = wd_all.reshape(config.N_DAYS, 24)      # (N_DAYS, 24)

    day0       = _dt(2018, 7, 1)
    day_labels = [(day0 + _td(days=d)).strftime("%-d %b") for d in range(config.N_DAYS)]

    n_days = config.N_DAYS
    fig, axes = plt.subplots(
        1, n_days,
        figsize=(n_days * 2.6, 4.0),
        subplot_kw={"projection": "polar"},
        constrained_layout=True,
    )

    for d, (ax, label) in enumerate(zip(axes, day_labels)):
        _draw_rose(ax, wd_by_day[d])
        ax.set_title(label, fontsize=14, fontweight="bold", pad=12)

    fig.suptitle(
        "Mean Diurnal Wind Direction (7b Current Urban)  |  "
        "Urban LA County  |  July 1–10 2018 PDT",
        fontsize=16, fontweight="bold",
    )

    fp = save_fig(fig, "bar_plots", "wind_daily_roses", None)
    plt.close(fig)
    print(f"Daily wind roses saved → {fp.name}")


# ── Figure 2: Daily ΔWSPD bar chart ────────────────────────────────────────

def plot_wind_speed_impact(
    abs_hourly_path: Path = None,
    impact_hourly_path: Path = None,
) -> None:
    """
    Grouped bar chart of daily mean ΔWSPD (one cluster per day, one bar per
    factor), with 7b mean wind speed overlaid on a twin right axis.
    """
    apply_rcparams()

    if abs_hourly_path is None:
        abs_hourly_path = config.CSV_DIR / "absolute_hourly_stats.csv"
    if impact_hourly_path is None:
        impact_hourly_path = config.CSV_DIR / "impact_hourly_stats.csv"

    # ── 7b absolute daily wind speed ───────────────────────────────────────
    wspd_7b_daily = None
    if abs_hourly_path.exists():
        ah   = pd.read_csv(abs_hourly_path)
        u_7b = (ah[(ah["scenario"] == "7b") & (ah["variable"] == "U10")]
                .sort_values("hour_index")["hourly_mean"].values[:config.N_HOURS])
        v_7b = (ah[(ah["scenario"] == "7b") & (ah["variable"] == "V10")]
                .sort_values("hour_index")["hourly_mean"].values[:config.N_HOURS])
        wspd_7b_hrly  = np.sqrt(u_7b**2 + v_7b**2)
        wspd_7b_daily = wspd_7b_hrly.reshape(config.N_DAYS, 24).mean(axis=1)

    # ── ΔWSPD per day per factor ───────────────────────────────────────────
    wspd_df = pd.DataFrame()
    if impact_hourly_path.exists():
        hdf    = pd.read_csv(impact_hourly_path)
        wspd_h = hdf[hdf["variable"] == "WSPD"].copy()
        if not wspd_h.empty:
            wspd_h["day_idx"] = wspd_h["hour_index"] // 24
            wspd_df = (wspd_h
                       .groupby(["pair", "day_idx"], as_index=False)["hourly_mean"]
                       .mean()
                       .rename(columns={"hourly_mean": "daily_mean"}))

    # ── Figure ─────────────────────────────────────────────────────────────
    fig, ax_bar = plt.subplots(1, 1, figsize=(11, 4.5), constrained_layout=False)
    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.09, right=0.88)

    factors   = config.BAR_FACTOR_ORDER
    n_factors = len(factors)
    n_days    = config.N_DAYS
    bar_w     = 0.11
    offsets   = np.linspace(-(n_factors - 1) / 2,
                             (n_factors - 1) / 2, n_factors) * bar_w

    day0       = _dt(2018, 7, 1)
    day_labels = [(day0 + _td(days=d)).strftime("%-d %b") for d in range(n_days)]

    for f, off in zip(factors, offsets):
        if wspd_df.empty:
            continue
        fac_df = wspd_df[wspd_df["pair"] == f].sort_values("day_idx").reset_index(drop=True)
        if fac_df.empty:
            continue
        x    = np.arange(n_days) + off
        vals = fac_df["daily_mean"].values.astype(float)
        ax_bar.bar(x, vals, width=bar_w,
                   color=config.FACTOR_COLORS.get(f, "0.5"),
                   alpha=0.88, zorder=2, label=pair_label(f))

    ax_bar.axhline(0, color="0.3", lw=0.8, zorder=3)
    ax_bar.set_ylabel("Change in 10m Wind Speed  [m s⁻¹]", fontsize=13)
    ax_bar.set_xticks(np.arange(n_days))
    ax_bar.set_xticklabels(day_labels, fontsize=12)
    ax_bar.set_xlabel("Date (PDT)", fontsize=13)
    ax_bar.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5, symmetric=True))
    ax_bar.grid(axis="y", lw=0.4, color="0.88", zorder=0)
    ax_bar.set_axisbelow(True)

    # Twin axis: 7b absolute mean wind speed reference line
    if wspd_7b_daily is not None:
        ax2 = ax_bar.twinx()
        ax2.plot(np.arange(n_days), wspd_7b_daily,
                 color="0.25", lw=1.6, ls="--", marker="o", markersize=4,
                 zorder=5, label="10m Wind Speed (Current Urban)")
        ax2.set_ylabel("10m Wind Speed  [m s⁻¹]", fontsize=12, color="0.35")
        ax2.tick_params(labelsize=11, colors="0.35")
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color("0.6")
        ax2.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))

        h1, l1 = ax_bar.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(h1 + h2, l1 + l2, fontsize=13, ncol=4,
                   loc="lower center", bbox_to_anchor=(0.5, 0.0),
                   framealpha=0.9, borderaxespad=0.3)
    else:
        fig.legend(fontsize=13, ncol=n_factors, loc="lower center",
                   bbox_to_anchor=(0.5, 0.0), framealpha=0.9)

    fig.suptitle(
        "Daily Wind Speed Impact  |  Urban LA County  |  July 1–10 2018 PDT",
        fontsize=15, fontweight="bold",
    )

    fp = save_fig(fig, "bar_plots", "wind_speed_impact", None)
    plt.close(fig)
    print(f"Wind speed impact figure saved → {fp.name}")


# ── Convenience wrapper (called from run_plots.py) ─────────────────────────

def plot_wind_analysis() -> None:
    """Generate both wind figures."""
    plot_wind_daily_roses()
    plot_wind_speed_impact()


if __name__ == "__main__":
    plot_wind_analysis()
