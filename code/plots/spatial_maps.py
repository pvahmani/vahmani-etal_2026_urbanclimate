#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/spatial_maps.py — 2-D spatial impact maps.

For each variable, one figure with 6 panels (one per factor), sharing a
symmetric diverging colormap (RdBu_r, TwoSlopeNorm centred on 0).
The symmetric colour limits are computed across all 6 factor maps for
that variable, so colours are comparable between panels.

Boundary overlays (drawn over every panel):
    Black  dots : full metro perimeter
    Yellow dots : metro perimeter inside LA County

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/spatial_maps.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import matplotlib.cm as cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from plots.plot_utils import (
    apply_rcparams, save_fig, add_boundaries, var_label, var_units, pair_label, change_label
)
from analysis.compute_impacts import load_cached_impacts
from utils.wrf_io import load_coords
from utils.masks import load_masks


# ── Panel layout ───────────────────────────────────────────────────────────
# All 6 factors → 2 rows × 3 cols
NROWS, NCOLS = 2, 3
PANEL_W, PANEL_H = 4.0, 3.2   # inches per panel


# ── Build one 6-panel figure for a single variable ─────────────────────────

def _daily_mean_diff(arr: np.ndarray) -> np.ndarray:
    """
    Collapse a diff array to a single (ny, nx) field for spatial display.

    For time-varying (24, ny, nx): take the 24-h mean → (ny, nx).
    For static      (ny, nx)     : return as-is.

    NOTE (multi-day extension): for a multi-day analysis, replace the
    np.mean(axis=0) here with np.mean over the full time axis of the
    concatenated period array.
    """
    if arr.ndim == 3:
        return np.mean(arr, axis=0)    # daily mean: mean over 24 hours
    return arr                          # static (design params, etc.)


def plot_spatial_group(
    group_name: str,
    var_list: list[str],
    impacts: dict,
    masks: dict,
    lons: np.ndarray,
    lats: np.ndarray,
    display_mask: np.ndarray = None,
) -> list[tuple]:
    """
    Generate one 6-panel figure per variable in var_list.

    Parameters
    ----------
    group_name : variable group name (for filenames)
    var_list   : variables to map
    impacts    : pair_short → {varname: diff array}
    masks      : from utils.masks.load_masks()
    lons, lats : (ny, nx) coordinate arrays

    Returns
    -------
    list of (fig, stem, companion_df) tuples — caller handles saving
    """
    results = []

    for var in var_list:
        # Collect daily-mean 2D diff for each factor
        maps: dict[str, np.ndarray] = {}
        for short in config.BAR_FACTOR_ORDER:
            if var in impacts[short]:
                maps[short] = _daily_mean_diff(impacts[short][var])

        if not maps:
            print(f"  [spatial_maps] '{var}' not found in any impact cache — skipping")
            continue

        # Symmetric colour limits across all 6 panels
        vmax = max(np.nanpercentile(np.abs(arr), 98) for arr in maps.values())
        vmax = max(vmax, 1e-6)   # guard against all-zero fields
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

        fig, axes = plt.subplots(
            NROWS, NCOLS,
            figsize=(NCOLS * PANEL_W, NROWS * PANEL_H),
        )
        axes = axes.ravel()

        # Track plotted data for companion CSV
        csv_rows = []

        import matplotlib.pyplot as _plt
        _cmap = _plt.colormaps[config.CMAP_DIFF].copy()
        _cmap.set_bad(color="white", alpha=1.0)

        for idx, short in enumerate(config.BAR_FACTOR_ORDER):
            ax = axes[idx]

            if short not in maps:
                ax.set_visible(False)
                continue

            diff2d = maps[short]
            amask = masks["analysis_mask"]
            dmask = display_mask if display_mask is not None else amask

            # White out cells outside the display mask
            display = np.where(dmask, diff2d, np.nan)

            pcm = ax.pcolormesh(
                lons, lats, display,
                cmap=_cmap,
                norm=norm,
                shading="auto",
                rasterized=True,
            )

            # Boundary overlays
            add_boundaries(ax, masks, lons, lats, lw=0.8)

            ax.set_aspect("equal")
            ax.set_title(pair_label(short), fontsize=9, fontweight="bold", pad=3)
            ax.set_xlabel("Longitude", fontsize=7)
            ax.set_ylabel("Latitude",  fontsize=7)
            ax.tick_params(labelsize=6)

            # Companion CSV: urban-mask cells for this panel
            csv_rows.append({
                "pair":       short,
                "pair_label": pair_label(short),
                "variable":   var,
                "urban_mean": float(np.nanmean(diff2d[amask])),
                "urban_std":  float(np.nanstd(diff2d[amask])),
                "urban_p10":  float(np.nanpercentile(diff2d[amask], 10)),
                "urban_p50":  float(np.nanpercentile(diff2d[amask], 50)),
                "urban_p90":  float(np.nanpercentile(diff2d[amask], 90)),
                "vmax_used":  float(vmax),
            })

        # Shared colourbar (right side)
        cbar = fig.colorbar(
            cm.ScalarMappable(norm=norm, cmap=_cmap),
            ax=axes, orientation="vertical",
            shrink=0.7, pad=0.02, aspect=25,
        )
        units = var_units(var)
        cbar.set_label(change_label(var), fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        fig.suptitle(
            f"Urban Heat Impact: {var_label(var)}  |  July 6 2018 PDT  |  Daily Mean",
            fontsize=10, fontweight="bold",
        )

        companion_df = pd.DataFrame(csv_rows)
        stem = f"spatial_{group_name}_{var}"
        results.append((fig, stem, companion_df))

    return results


# ── All groups ─────────────────────────────────────────────────────────────

def plot_all_spatial_maps(ref_scenario: str = "7b") -> None:
    """
    Generate spatial impact maps for all variable groups.

    Parameters
    ----------
    ref_scenario : scenario used to read XLAT/XLONG grid coordinates
    """
    apply_rcparams()

    print("Loading cached impacts ...", end="", flush=True)
    impacts = load_cached_impacts()
    print(" done")

    print("Loading coordinates ...", end="", flush=True)
    coords = load_coords(ref_scenario)
    lons   = coords["XLONG"]
    lats   = coords["XLAT"]
    masks  = load_masks()
    print(" done")

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        print(f"  Spatial maps: {group_name} ...")

        # Version 1: metro-masked (all metro cells, incl. those outside LA County)
        figs_metro = plot_spatial_group(
            group_name, var_list, impacts, masks, lons, lats,
            display_mask=masks["metro_mask"],
        )
        for fig, stem, companion_df in figs_metro:
            fp = save_fig(fig, "spatial_maps", stem, companion_df)
            plt.close(fig)
            print(f"    → {fp.name}")

        # Version 2: urban LA County only (analysis_mask = metro ∩ LA County)
        figs_LAurban = plot_spatial_group(
            group_name, var_list, impacts, masks, lons, lats,
            display_mask=masks["analysis_mask"],
        )
        for fig, stem, companion_df in figs_LAurban:
            fp = save_fig(fig, "spatial_maps_LAurban", stem + "_LAurban", None)
            plt.close(fig)
            print(f"    → {fp.name}")

        # Version 3: full domain (no masking — all grid cells shown)
        full_mask = np.ones(masks["metro_mask"].shape, dtype=bool)
        figs_full = plot_spatial_group(
            group_name, var_list, impacts, masks, lons, lats,
            display_mask=full_mask,
        )
        for fig, stem, companion_df in figs_full:
            fp = save_fig(fig, "spatial_maps_full", stem + "_full", None)
            plt.close(fig)
            print(f"    → {fp.name}")

    print("Spatial maps done.")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_all_spatial_maps()
