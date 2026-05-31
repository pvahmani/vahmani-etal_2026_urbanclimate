"""
plots/plot_utils.py — Shared utilities for all plot modules.

Provides:
    save_fig(fig, subdir, stem)         save figure + companion CSV
    add_boundaries(ax, masks, lons, lats)  overlay black/yellow boundary contours
    factor_color(short)                 colour for a scenario pair
    apply_rcparams()                    publication-quality matplotlib defaults
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


# ── Matplotlib defaults ────────────────────────────────────────────────────

def apply_rcparams() -> None:
    """Apply publication-quality matplotlib settings (call once at script start)."""
    mpl.rcParams.update({
        "figure.dpi":        config.FIGURE_DPI,
        "savefig.dpi":       config.FIGURE_DPI,
        "font.size":         9,
        "axes.titlesize":    10,
        "axes.labelsize":    9,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.fontsize":   8,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "figure.constrained_layout.use": True,
    })


# ── Figure + companion CSV saving ─────────────────────────────────────────

def save_fig(
    fig: "plt.Figure",
    subdir: str,
    stem: str,
    companion_df: "pd.DataFrame | None" = None,
) -> Path:
    """
    Save a figure to the session figures folder and optionally write
    a companion CSV containing the exact data plotted.

    Parameters
    ----------
    fig          : matplotlib Figure
    subdir       : subfolder within the session dir ('bar_plots', 'spatial_maps', …)
    stem         : filename stem (no extension)
    companion_df : DataFrame to save alongside the figure (same stem, .csv)

    Returns
    -------
    Path to the saved figure file.
    """
    session = config.get_session_figdir()
    fig_path = session / subdir / f"{stem}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")

    if companion_df is not None:
        csv_path = session / subdir / f"{stem}.csv"
        companion_df.to_csv(csv_path, index=False)

    return fig_path


# ── Colour helpers ─────────────────────────────────────────────────────────

def factor_color(short: str) -> str:
    """Return the line/bar colour for a scenario pair by its short key."""
    return config.FACTOR_COLORS.get(short, "black")


def sign_color(value: float, pos_color: str = "#D62728", neg_color: str = "#1F77B4") -> str:
    """Return red for positive impact, blue for negative."""
    return pos_color if value >= 0 else neg_color


# ── Spatial boundary overlays ──────────────────────────────────────────────

def add_boundaries(
    ax: "plt.Axes",
    masks: dict,
    lons: np.ndarray,
    lats: np.ndarray,
    lw: float = 0.8,
) -> None:
    """
    Overlay metro and LA County boundary lines on a spatial map axes.

    Uses scatter of boundary pixels rather than contours — avoids artefacts
    when the boundary is a single-pixel-wide mask.

    Black  = full metro boundary  (metro_boundary)
    Yellow = metro boundary inside LA County  (metro_boundary & la_mask)

    Parameters
    ----------
    ax    : matplotlib axes (no projection required)
    masks : dict from utils.masks.load_masks()
    lons  : (ny, nx) longitude array
    lats  : (ny, nx) latitude  array
    lw    : marker size proxy (used as markersize)
    """
    # Metro perimeter boundary
    bk = masks["boundary_black"]
    ax.plot(
        lons[bk], lats[bk],
        ".", color="0.15",
        markersize=lw, markeredgewidth=0, rasterized=True,
        label="Metro boundary",
    )

    # LA County boundary: metro perimeter inside LA County
    yl = masks["boundary_yellow"]
    ax.plot(
        lons[yl], lats[yl],
        ".", color="orange",
        markersize=lw * 1.4, markeredgewidth=0, rasterized=True,
        label="LA County boundary",
    )

    # LA County boundary running through the urban metro interior
    if "la_urban_boundary" in masks:
        lb = masks["la_urban_boundary"]
        ax.plot(
            lons[lb], lats[lb],
            ".", color="orange",
            markersize=lw * 1.6, markeredgewidth=0, rasterized=True,
            label="LA County boundary (interior)",
        )


# ── Variable metadata helpers ──────────────────────────────────────────────

def var_label(varname: str) -> str:
    """Human-readable label for a variable (e.g. 'T2' → '2m Air Temp')."""
    meta = config.DESIGN_PARAM_META.get(varname) or config.VAR_META.get(varname, {})
    return meta.get("label", varname)


def var_units(varname: str) -> str:
    """Physical units string for a variable."""
    meta = config.DESIGN_PARAM_META.get(varname) or config.VAR_META.get(varname, {})
    return meta.get("units", "")


def pair_label(short: str) -> str:
    """Long display name for a scenario pair short key."""
    for _, _, label, s in config.SCENARIO_PAIRS:
        if s == short:
            return label
    return short


def change_label(varname: str) -> str:
    """
    Axis label for the change (impact) in a variable.

    For temperature variables, returns a fully descriptive label that avoids
    the delta symbol.  For all others, returns 'Change in {var_label} [units]'.
    """
    units = var_units(varname)
    if varname == "T2":
        return f"Near-Surface Air Temperature Change  [{units}]"
    if varname == "TSK":
        return f"Surface Temperature Change  [{units}]"
    label = var_label(varname)
    return f"Change in {label}  [{units}]"
