#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/bar_plots_abs.py — Horizontal bar plots of absolute daily means.

For each variable group, one figure with subplots.  Each subplot shows
3 horizontal bars (7b / 84 / 7c) with ±1 spatial-std error bars.

The x-axis is set to a tight range around the data (not from zero) so
that scenario differences are visible even for variables with large
baseline values (e.g. T2 ~ 305 K).

Output subfolder: <session>/bar_absolute/

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/bar_plots_abs.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from plots.plot_utils import apply_rcparams, save_fig, var_label, var_units


# ── Layout ─────────────────────────────────────────────────────────────────

_LAYOUT = {
    "temperature":   (2, 3.8, 3.0),
    "heat_fluxes":   (3, 3.8, 3.0),
    "radiation":     (3, 3.8, 3.0),
    "wind":          (2, 3.8, 3.0),
    "land_surface":  (3, 3.8, 3.0),
    "soil":          (2, 3.8, 3.0),
    "design_inputs": (2, 3.8, 3.0),
}

N_SCENARIOS = len(config.ABS_SCENARIOS)   # derived from config
Y_POS       = np.arange(N_SCENARIOS)


# ── Single-axes bar chart ──────────────────────────────────────────────────

def _plot_one_abs_bar(ax: plt.Axes, var: str, daily_df: pd.DataFrame) -> None:
    """
    Draw a 3-bar horizontal chart for one variable on ax.

    Bars ordered top-to-bottom: 7b, 84, 7c (matching ABS_SCENARIOS).
    X-axis range is tight around the data so inter-scenario differences
    are clearly visible.
    """
    subset = (
        daily_df[daily_df["variable"] == var]
        .set_index("scenario")
        .reindex(config.ABS_SCENARIOS)
    )

    values = subset["daily_mean"].values.astype(float)
    stds   = subset["daily_std"].values.astype(float)

    # Convert K → °C for temperature variables (offset shifts values, not std)
    if var in config.KELVIN_VARS:
        values = values + config.KELVIN_TO_CELSIUS

    colors = [config.ABS_SCENARIO_COLORS.get(sc, "gray") for sc in config.ABS_SCENARIOS]
    labels = [config.ABS_SCENARIO_LABELS.get(sc, sc) for sc in config.ABS_SCENARIOS]

    ax.barh(
        Y_POS, values,
        xerr=stds,
        color=colors,
        error_kw={"elinewidth": 0.9, "capsize": 3.0, "ecolor": "0.3"},
        height=0.55,
        zorder=2,
    )

    # Tick labels (scenario names)
    ax.set_yticks(Y_POS)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()   # 7b at top

    # x-range: covers all bars + full error bars + 10 % outer padding.
    # Never extends below 0 for physically non-negative variables.
    finite_v = values[np.isfinite(values)]
    finite_s = stds[np.isfinite(stds)]
    if len(finite_v) > 0:
        max_std = float(np.nanmax(finite_s)) if len(finite_s) > 0 else 0.0
        x_lo = float(np.nanmin(finite_v)) - max_std
        x_hi = float(np.nanmax(finite_v)) + max_std
        span = max(x_hi - x_lo, 1e-9)
        x_lo -= 0.05 * span
        x_hi += 0.10 * span
        # Clip lower bound to 0 for variables whose values are all non-negative
        if np.nanmin(finite_v) >= 0:
            x_lo = max(0.0, x_lo)
        ax.set_xlim(x_lo, x_hi)

    units = var_units(var)
    ax.set_xlabel(f"[{units}]", fontsize=8)
    ax.set_title(var_label(var), fontsize=9, fontweight="bold", pad=4)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    ax.grid(axis="x", lw=0.4, color="0.85", zorder=0)
    ax.set_axisbelow(True)


# ── Group figure ───────────────────────────────────────────────────────────

def plot_abs_bar_group(
    group_name: str,
    var_list: list,
    daily_df: pd.DataFrame,
) -> "plt.Figure | None":
    """Build and return the absolute bar-plot figure for one variable group."""
    available = set(daily_df["variable"].unique())
    var_list  = [v for v in var_list if v in available]
    if not var_list:
        print(f"  [bar_abs] No data for group '{group_name}' — skipping")
        return None

    ncols, pw, ph = _LAYOUT.get(group_name, (3, 3.8, 3.0))
    nrows = (len(var_list) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * pw, nrows * ph))
    axes = np.atleast_1d(axes).ravel()

    for i, var in enumerate(var_list):
        _plot_one_abs_bar(axes[i], var, daily_df)

    for j in range(len(var_list), len(axes)):
        axes[j].set_visible(False)

    start  = config.ANALYSIS_START_UTC
    end    = config.ANALYSIS_END_UTC
    period = f"{start.strftime('%-d %b')}–{end.strftime('%-d %b %Y')} PDT"
    group_title = group_name.replace("_", " ").title()
    fig.suptitle(
        f"Absolute Values — {group_title}  |  {period}  |  Urban LA County",
        fontsize=10, fontweight="bold",
    )
    return fig


# ── All groups ─────────────────────────────────────────────────────────────

def plot_all_abs_bars(daily_csv: Path = None) -> None:
    """
    Generate absolute bar-plot figures for all variable groups and save
    to the session figures folder.
    """
    apply_rcparams()

    if daily_csv is None:
        daily_csv = config.CSV_DIR / "absolute_daily_stats.csv"

    daily_df = pd.read_csv(daily_csv)
    print(f"Loaded {len(daily_df)} rows from {daily_csv.name}")

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        print(f"  Abs bar group: {group_name} ...", end="", flush=True)

        fig = plot_abs_bar_group(group_name, var_list, daily_df)
        if fig is None:
            continue

        group_vars   = [v for v in var_list if v in set(daily_df["variable"])]
        companion_df = daily_df[daily_df["variable"].isin(group_vars)].copy()
        stem = f"abs_bar_{group_name}"
        fp   = save_fig(fig, "bar_absolute", stem, companion_df)
        plt.close(fig)
        print(f" saved → {fp.name}")

    print("Absolute bar plots done.")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_all_abs_bars()
