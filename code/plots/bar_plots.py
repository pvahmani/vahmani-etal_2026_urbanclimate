#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/bar_plots.py — Horizontal bar plots of daily-mean impacts.

One figure per variable group (temperature, heat_fluxes, radiation,
wind, land_surface, soil).  Each subplot = one variable; each bar = one
factor.  Bars are red (positive impact) or blue (negative impact);
error bars show spatial std over the urban LA County domain.

Bar order (top → bottom):
    Climate Change, Total Urbanization, Built Surfaces,
    Anthropogenic Heat, Vegetation, Irrigation

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/bar_plots.py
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
    apply_rcparams, save_fig, sign_color, var_label, var_units, pair_label, change_label
)


# ── Layout helpers ─────────────────────────────────────────────────────────

# (ncols, panel_w_in, panel_h_in) per group
_LAYOUT = {
    "temperature":   (2, 3.8, 3.2),
    "heat_fluxes":   (3, 3.8, 3.2),
    "radiation":     (3, 3.8, 3.2),
    "wind":          (2, 3.8, 3.2),
    "land_surface":  (3, 3.8, 3.2),
    "soil":          (2, 3.8, 3.2),
    "design_inputs": (2, 3.8, 3.2),
}

N_FACTORS = len(config.BAR_FACTOR_ORDER)
Y_POS     = np.arange(N_FACTORS)   # 0 = top factor after invert_yaxis


# ── Single-axes bar chart ──────────────────────────────────────────────────

def _plot_one_bar(ax: plt.Axes, var: str, daily_df: pd.DataFrame) -> None:
    """
    Draw a horizontal bar chart for one variable on ax.

    Layout: top bar = Climate Change, bottom = Irrigation (after y-invert).
    """
    subset = (
        daily_df[daily_df["variable"] == var]
        .set_index("pair")
        .reindex(config.BAR_FACTOR_ORDER)
    )

    values = subset["daily_mean"].values
    stds   = subset["daily_std"].values
    labels = [pair_label(s) for s in config.BAR_FACTOR_ORDER]
    colors = [sign_color(v) for v in values]

    bars = ax.barh(
        Y_POS, values,
        xerr=stds,
        color=colors,
        error_kw={"elinewidth": 0.8, "capsize": 2.5, "ecolor": "0.3"},
        height=0.6,
        zorder=2,
    )

    # Zero line
    ax.axvline(0, color="0.2", lw=0.8, zorder=3)

    # Dashed separator between urban elements (top 4) and aggregates (bottom 2)
    sep = config.BAR_SEPARATOR_AFTER + 0.5
    ax.axhline(sep, color="0.35", lw=1.0, ls="--", zorder=4)

    # Axis formatting
    ax.set_yticks(Y_POS)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()   # Climate Change at top

    units = var_units(var)
    ax.set_xlabel(change_label(var), fontsize=8)
    ax.set_title(var_label(var), fontsize=9, fontweight="bold", pad=4)

    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5, symmetric=True))
    ax.grid(axis="x", lw=0.4, color="0.85", zorder=0)
    ax.set_axisbelow(True)


# ── Group figure ───────────────────────────────────────────────────────────

def _build_group_fig(
    group_name: str,
    var_list: list[str],
    daily_df: pd.DataFrame,
    plot_fn,
    title: str,
) -> plt.Figure:
    """
    Build and return a bar-plot figure for a list of variables with an
    explicit figure title.

    Parameters
    ----------
    group_name : key from _LAYOUT (used to look up ncols/panel size)
    var_list   : list of variable names to plot (one subplot each)
    daily_df   : impact_daily_stats.csv as a DataFrame
    plot_fn    : function(ax, var, daily_df) that draws one subplot
    title      : figure suptitle string
    """
    available = set(daily_df["variable"].unique())
    var_list  = [v for v in var_list if v in available]
    if not var_list:
        return None

    ncols, pw, ph = _LAYOUT.get(group_name, (3, 3.8, 3.2))
    nrows = (len(var_list) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * pw, nrows * ph),
    )
    axes = np.atleast_1d(axes).ravel()

    for i, var in enumerate(var_list):
        plot_fn(axes[i], var, daily_df)

    for j in range(len(var_list), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=10, fontweight="bold")
    return fig


def plot_bar_group(
    group_name: str,
    var_list: list[str],
    daily_df: pd.DataFrame,
) -> plt.Figure:
    """
    Build and return the bar-plot figure for one variable group.

    Parameters
    ----------
    group_name : key from config.PLOT_VAR_GROUPS (used in filename/title)
    var_list   : list of variable names to plot (one subplot each)
    daily_df   : impact_daily_stats.csv as a DataFrame
    """
    # Filter to variables actually present in the CSV
    available = set(daily_df["variable"].unique())
    var_list  = [v for v in var_list if v in available]
    if not var_list:
        print(f"  [bar_plots] No data for group '{group_name}' — skipping")
        return None

    group_title = group_name.replace("_", " ").title()
    title = f"Urban Heat Impacts — {group_title}  |  July 6 2018 PDT  |  Urban LA County"
    return _build_group_fig(group_name, var_list, daily_df, _plot_one_bar, title)


# ── All groups ─────────────────────────────────────────────────────────────

def plot_all_bars(daily_csv: Path = None) -> None:
    """
    Generate bar-plot figures for all variable groups and save to the
    session figures folder with companion CSVs.

    Parameters
    ----------
    daily_csv : path to impact_daily_stats.csv; defaults to config.CSV_DIR location
    """
    apply_rcparams()

    if daily_csv is None:
        daily_csv = config.CSV_DIR / "impact_daily_stats.csv"

    daily_df = pd.read_csv(daily_csv)
    print(f"Loaded {len(daily_df)} rows from {daily_csv.name}")

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        print(f"  Plotting bar group: {group_name} ...", end="", flush=True)

        # ── A1: land_surface → one figure per variable ──────────────────
        if group_name == "land_surface":
            for var in var_list:
                print(f"  Plotting bar: {var} ...", end="", flush=True)
                avail = set(daily_df["variable"].unique())
                if var not in avail:
                    print(" no data"); continue
                fig = _build_group_fig(group_name, [var], daily_df, _plot_one_bar,
                                       f"Urban Heat Impact: {var_label(var)}  |  July 1–10 2018 PDT  |  Urban LA County")
                if fig is None:
                    print(" no data"); continue
                companion = daily_df[daily_df["variable"] == var].copy()
                stem = f"bar_land_{var.lower()}"
                fp = save_fig(fig, "bar_plots", stem, companion)
                plt.close(fig)
                print(f" saved → {fp.name}")
            continue  # skip the normal group processing below

        # ── A2: wind → two figures: WSPD/U10/V10 and PBLH ──────────────
        if group_name == "wind":
            wind_speed_vars = [v for v in var_list if v != "PBLH"]
            pblh_vars       = [v for v in var_list if v == "PBLH"]
            avail = set(daily_df["variable"].unique())

            if wind_speed_vars:
                print(f"  Plotting bar group: wind_speed ...", end="", flush=True)
                fig = _build_group_fig("wind", wind_speed_vars, daily_df, _plot_one_bar,
                                       "Urban Heat Impact: Wind  |  July 1–10 2018 PDT  |  Urban LA County")
                if fig:
                    companion = daily_df[daily_df["variable"].isin(wind_speed_vars)].copy()
                    fp = save_fig(fig, "bar_plots", "bar_wind_speed", companion)
                    plt.close(fig)
                    print(f" saved → {fp.name}")
                else:
                    print(" no data")

            if pblh_vars:
                print(f"  Plotting bar: PBLH ...", end="", flush=True)
                fig = _build_group_fig("wind", pblh_vars, daily_df, _plot_one_bar,
                                       "Urban Heat Impact: PBL Height  |  July 1–10 2018 PDT  |  Urban LA County")
                if fig:
                    companion = daily_df[daily_df["variable"].isin(pblh_vars)].copy()
                    fp = save_fig(fig, "bar_plots", "bar_pblh", companion)
                    plt.close(fig)
                    print(f" saved → {fp.name}")
                else:
                    print(" no data")
            continue

        # ── A3: radiation → 4-var figure + net radiation figure ─────────
        if group_name == "radiation":
            # Reduced set: keep only surface radiation budget terms
            rad_keep = [v for v in var_list if v in ("SWDNB", "SWUPB", "LWDNB", "LWUPB")]
            avail = set(daily_df["variable"].unique())

            if rad_keep:
                print(f"  Plotting bar group: radiation ...", end="", flush=True)
                fig = _build_group_fig("radiation", rad_keep, daily_df, _plot_one_bar,
                                       "Urban Heat Impact: Surface Radiation  |  July 1–10 2018 PDT  |  Urban LA County")
                if fig:
                    companion = daily_df[daily_df["variable"].isin(rad_keep)].copy()
                    fp = save_fig(fig, "bar_plots", "bar_radiation", companion)
                    plt.close(fig)
                    print(f" saved → {fp.name}")
                else:
                    print(" no data")

            # Net radiation: Rnet = SWDNB - SWUPB + LWDNB - LWUPB
            rnet_vars = ["SWDNB", "SWUPB", "LWDNB", "LWUPB"]
            if all(v in avail for v in rnet_vars):
                print(f"  Plotting bar: net_radiation ...", end="", flush=True)
                # Build a synthetic RNET dataframe row by row
                rnet_rows = []
                for short in config.PAIR_SHORTS:
                    sub = daily_df[daily_df["pair"] == short]
                    def _get(v):
                        r = sub[sub["variable"] == v]
                        return r["daily_mean"].values if not r.empty else None
                    sw_dn = _get("SWDNB"); sw_up = _get("SWUPB")
                    lw_dn = _get("LWDNB"); lw_up = _get("LWUPB")
                    if any(x is None for x in [sw_dn, sw_up, lw_dn, lw_up]):
                        continue
                    rnet_mean = sw_dn - sw_up + lw_dn - lw_up
                    base = sub[sub["variable"] == "SWDNB"].copy()
                    base["variable"] = "RNET"
                    base["daily_mean"] = rnet_mean
                    # set other stat cols to 0 so _plot_one_bar doesn't crash
                    for col in ["daily_std", "daily_p10", "daily_p25", "daily_p50", "daily_p75", "daily_p90"]:
                        if col in base.columns:
                            base[col] = 0.0
                    rnet_rows.append(base)
                if rnet_rows:
                    rnet_df_all = pd.concat([daily_df[daily_df["variable"] != "RNET"]] + rnet_rows, ignore_index=True)
                    # Temporarily add RNET to VAR_META if not present
                    if "RNET" not in config.VAR_META:
                        config.VAR_META["RNET"] = {"label": "Net Radiation (SW+LW)", "units": "W m⁻²"}
                    fig = _build_group_fig("radiation", ["RNET"], rnet_df_all, _plot_one_bar,
                                           "Urban Heat Impact: Net Radiation  |  July 1–10 2018 PDT  |  Urban LA County")
                    if fig:
                        fp = save_fig(fig, "bar_plots", "bar_net_radiation", pd.concat(rnet_rows))
                        plt.close(fig)
                        print(f" saved → {fp.name}")
                    else:
                        print(" no data")
                else:
                    print(" insufficient data for net radiation")
            continue

        # ── Default: grouped figure ──────────────────────────────────────
        avail = set(daily_df["variable"].unique())
        var_list_filt = [v for v in var_list if v in avail]

        fig = plot_bar_group(group_name, var_list_filt, daily_df)
        if fig is None:
            print(" no data")
            continue

        # Companion CSV: rows for this group only
        companion_df  = daily_df[daily_df["variable"].isin(var_list_filt)].copy()

        stem = f"bar_{group_name}"
        fp   = save_fig(fig, "bar_plots", stem, companion_df)
        plt.close(fig)
        print(f" saved → {fp.name}")

    print("Bar plots done.")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_all_bars()
