#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
plots/spatial_maps_abs.py — Absolute-value 2-D spatial maps for 3 scenarios.

For each variable, one figure with 3 panels (7b / 84 / 7c) in a single row.
Colour limits are shared across the 3 panels for each variable.

Colourmap choice:
  - Diverging (RdBu_r): variables that can be positive or negative
    (U10, V10, GRDFLX).
  - Sequential: all other variables, using per-variable cmaps from
    config.ABS_VAR_CMAPS.

Output subfolder: <session>/spatial_absolute/

Run standalone:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python plots/spatial_maps_abs.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from plots.plot_utils import apply_rcparams, save_fig, add_boundaries, var_label, var_units
from analysis.compute_absolute import load_cached_absolute
from utils.wrf_io import load_coords
from utils.masks import load_masks

# Diverging cmaps need TwoSlopeNorm centered at 0.
# NOTE: RdYlBu_r is intentionally excluded — for temperature absolute values
# it acts as a sequential colormap (blue=cool, red=warm).
_DIVERGING = {"RdBu_r", "bwr", "seismic"}

# ── Layout ─────────────────────────────────────────────────────────────────
PANEL_W, PANEL_H = 4.5, 3.6   # inches per panel


def _time_mean(arr: np.ndarray) -> np.ndarray:
    """Collapse (T, ny, nx) → (ny, nx) via time mean; static arrays pass through."""
    return np.mean(arr, axis=0) if arr.ndim == 3 else arr


def _make_norm(cmap_name: str, all_arrays: list) -> mcolors.Normalize:
    """
    Build an appropriate Normalize for the given cmap and data arrays.

    For diverging cmaps: TwoSlopeNorm centred at 0 with symmetric limits.
    For sequential:      simple Normalize(vmin, vmax) from 2nd/98th percentile.
    """
    all_vals = np.concatenate([a[np.isfinite(a)].ravel() for a in all_arrays])
    if len(all_vals) == 0:
        return mcolors.Normalize(vmin=0, vmax=1)

    if cmap_name in _DIVERGING:
        vmax = max(np.abs(np.percentile(all_vals, [2, 98]))).item()
        vmax = max(vmax, 1e-9)
        return mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    else:
        vmin = float(np.percentile(all_vals, 2))
        vmax = float(np.percentile(all_vals, 98))
        if vmax - vmin < 1e-9:
            vmax = vmin + 1e-9
        return mcolors.Normalize(vmin=vmin, vmax=vmax)


def plot_abs_spatial_group(
    group_name: str,
    var_list: list,
    abs_data: dict,
    masks: dict,
    lons: np.ndarray,
    lats: np.ndarray,
    display_mask: np.ndarray = None,
) -> list:
    """
    Generate one 3-panel (1×3) figure per variable in var_list.

    Returns list of (fig, stem, companion_df) tuples.
    """
    results = []

    for var in var_list:
        # Collect time-mean 2D fields for each scenario
        maps = {}
        for sc in config.ABS_SCENARIOS:
            if sc in abs_data and var in abs_data[sc]:
                maps[sc] = _time_mean(abs_data[sc][var])

        if not maps:
            print(f"  [spatial_abs] '{var}' not in any scenario cache — skipping")
            continue

        # Convert temperature variables from K to °C for display
        if var in config.KELVIN_VARS:
            maps = {sc: arr + config.KELVIN_TO_CELSIUS for sc, arr in maps.items()}

        cmap_name = config.ABS_VAR_CMAPS.get(var, config.ABS_DEFAULT_CMAP)
        norm      = _make_norm(cmap_name, list(maps.values()))

        n_sc = len(config.ABS_SCENARIOS)
        if n_sc <= 3:
            nrows, ncols = 1, n_sc
        else:
            ncols = 2
            nrows = (n_sc + 1) // 2
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(ncols * PANEL_W, nrows * PANEL_H),
        )

        axes_flat = np.atleast_1d(axes).ravel()
        csv_rows  = []
        amask     = masks["analysis_mask"]

        import matplotlib.pyplot as _plt
        import copy as _copy

        for idx, sc in enumerate(config.ABS_SCENARIOS):
            ax = axes_flat[idx]

            if sc not in maps:
                ax.set_visible(False)
                continue

            field = maps[sc]
            dmask = display_mask if display_mask is not None else amask
            display_field = np.where(dmask, field, np.nan)
            _cmap = _plt.colormaps[cmap_name].copy()
            _cmap.set_bad(color="white", alpha=1.0)
            ax.pcolormesh(
                lons, lats, display_field,
                cmap=_cmap,
                norm=norm,
                shading="auto",
                rasterized=True,
            )
            add_boundaries(ax, masks, lons, lats, lw=0.8)
            ax.set_aspect("equal")
            ax.set_title(
                config.ABS_SCENARIO_LABELS.get(sc, sc),
                fontsize=9, fontweight="bold", pad=3,
                color=config.ABS_SCENARIO_COLORS.get(sc, "black"),
            )
            ax.set_xlabel("Longitude", fontsize=7)
            ax.set_ylabel("Latitude",  fontsize=7)
            ax.tick_params(labelsize=6)

            csv_rows.append({
                "scenario":       sc,
                "scenario_label": config.ABS_SCENARIO_LABELS.get(sc, sc),
                "variable":       var,
                "urban_mean":     float(np.nanmean(field[amask])),
                "urban_std":      float(np.nanstd(field[amask])),
                "urban_p10":      float(np.nanpercentile(field[amask], 10)),
                "urban_p50":      float(np.nanpercentile(field[amask], 50)),
                "urban_p90":      float(np.nanpercentile(field[amask], 90)),
            })

        # Hide any unused panels
        for j in range(len(config.ABS_SCENARIOS), len(axes_flat)):
            axes_flat[j].set_visible(False)

        # Shared colorbar
        units = var_units(var)
        sm    = cm.ScalarMappable(norm=norm, cmap=_cmap)
        cbar  = fig.colorbar(sm, ax=axes_flat.tolist(), orientation="vertical",
                             shrink=0.85, pad=0.02, aspect=25)
        cbar.set_label(f"{var_label(var)}  [{units}]", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        start = config.ANALYSIS_START_UTC
        end   = config.ANALYSIS_END_UTC
        period = f"{start.strftime('%-d %b')}–{end.strftime('%-d %b %Y')} PDT  |  {config.N_DAYS}-day mean"
        fig.suptitle(
            f"Absolute: {var_label(var)}  |  {period}  |  Urban LA County",
            fontsize=10, fontweight="bold",
        )

        companion_df = pd.DataFrame(csv_rows)
        stem         = f"abs_spatial_{group_name}_{var}"
        results.append((fig, stem, companion_df))

    return results


# ── All groups ─────────────────────────────────────────────────────────────

def plot_all_abs_spatial_maps(ref_scenario: str = "7b") -> None:
    """Generate 3-panel absolute spatial maps for all variable groups."""
    apply_rcparams()

    print("Loading absolute scenario caches ...", end="", flush=True)
    abs_data = load_cached_absolute()
    print(" done")

    print("Loading coordinates ...", end="", flush=True)
    coords = load_coords(ref_scenario)
    lons   = coords["XLONG"]
    lats   = coords["XLAT"]
    masks  = load_masks()
    print(" done")

    for group_name, var_list in config.PLOT_VAR_GROUPS.items():
        print(f"  Abs spatial maps: {group_name} ...")

        # Version 1: metro-masked (all metro cells, incl. those outside LA County)
        figs_metro = plot_abs_spatial_group(
            group_name, var_list, abs_data, masks, lons, lats,
            display_mask=masks["metro_mask"],
        )
        for fig, stem, companion_df in figs_metro:
            fp = save_fig(fig, "spatial_absolute", stem, companion_df)
            plt.close(fig)
            print(f"    → {fp.name}")

        # Version 2: urban LA County only
        figs_LAurban = plot_abs_spatial_group(
            group_name, var_list, abs_data, masks, lons, lats,
            display_mask=masks["analysis_mask"],
        )
        for fig, stem, companion_df in figs_LAurban:
            fp = save_fig(fig, "spatial_absolute_LAurban", stem + "_LAurban", None)
            plt.close(fig)
            print(f"    → {fp.name}")

        # Version 3: full domain (no masking)
        full_mask = np.ones(masks["metro_mask"].shape, dtype=bool)
        figs_full = plot_abs_spatial_group(
            group_name, var_list, abs_data, masks, lons, lats,
            display_mask=full_mask,
        )
        for fig, stem, companion_df in figs_full:
            fp = save_fig(fig, "spatial_absolute_full", stem + "_full", None)
            plt.close(fig)
            print(f"    → {fp.name}")

    print("Absolute spatial maps done.")


def plot_7b_design_maps() -> None:
    """
    Generate single-panel spatial maps for the Current Urban (7b) scenario
    for design input variables (AHMAX_Wm2, IRR_pct, GVF_pct) plus LU_INDEX.
    These show the spatial distribution of urban design choices.
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import numpy as np

    apply_rcparams()

    from analysis.compute_absolute import load_cached_absolute
    from utils.wrf_io import load_coords, load_design_params
    from utils.masks import load_masks

    print("Loading absolute scenario caches ...", end="", flush=True)
    abs_data = load_cached_absolute()
    print(" done")

    coords = load_coords("7b")
    lons   = coords["XLONG"]
    lats   = coords["XLAT"]
    masks  = load_masks()
    amask  = masks["analysis_mask"]
    metro  = masks["metro_mask"]

    # ── Design parameters from wrfinput (already in abs cache if patched) ──
    design_var_info = [
        ("AHMAX_Wm2", "Max Anthropogenic Heat  [W m⁻²]",   "YlOrRd",  None),
        ("GVF_pct",   "Green Vegetation Fraction  [%]",     "YlGn",    None),
        ("IRR_pct",   "Irrigation Fraction  [%]",           "Blues",   None),
    ]

    sc = "7b"
    sc_label = config.ABS_SCENARIO_LABELS.get(sc, sc)

    for varname, cbar_label, cmap_name, _ in design_var_info:
        print(f"  7b design map: {varname} ...", end="", flush=True)
        if varname not in abs_data.get(sc, {}):
            print(f" not found in cache — skipping"); continue

        field = abs_data[sc][varname]   # (ny, nx)
        field_disp = np.where(metro, field, np.nan)

        vmin = np.nanpercentile(field_disp[metro], 1)
        vmax = np.nanpercentile(field_disp[metro], 99)

        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        _cmap = plt.colormaps[cmap_name].copy()
        _cmap.set_bad(color="white", alpha=1.0)
        norm  = mcolors.Normalize(vmin=vmin, vmax=vmax)

        ax.pcolormesh(lons, lats, field_disp, cmap=_cmap, norm=norm,
                      shading="auto", rasterized=True)
        add_boundaries(ax, masks, lons, lats, lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("Longitude", fontsize=7)
        ax.set_ylabel("Latitude",  fontsize=7)
        ax.tick_params(labelsize=6)

        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=_cmap),
                            ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label(cbar_label, fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        fig.suptitle(f"{sc_label}: {cbar_label.split('  [')[0]}  |  Urban LA County",
                     fontsize=10, fontweight="bold")

        fp = save_fig(fig, "spatial_absolute", f"abs7b_{varname}", None)
        plt.close(fig)
        print(f" → {fp.name}")

    # ── LU_INDEX ────────────────────────────────────────────────────────────
    print(f"  7b design map: LU_INDEX ...", end="", flush=True)
    lu_field = coords.get("LU_INDEX")
    if lu_field is not None:
        lu_disp = np.where(metro, lu_field.astype(float), np.nan)
        lu_cats = sorted(int(x) for x in np.unique(lu_disp[~np.isnan(lu_disp)]))
        n_cats  = len(lu_cats)

        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        _cmap = plt.colormaps["tab20"].copy()
        _cmap.set_bad(color="white", alpha=1.0)
        norm = mcolors.BoundaryNorm(
            [c - 0.5 for c in lu_cats] + [lu_cats[-1] + 0.5], _cmap.N
        )

        ax.pcolormesh(lons, lats, lu_disp, cmap=_cmap, norm=norm,
                      shading="auto", rasterized=True)
        add_boundaries(ax, masks, lons, lats, lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("Longitude", fontsize=7)
        ax.set_ylabel("Latitude",  fontsize=7)
        ax.tick_params(labelsize=6)

        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=_cmap),
                            ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label("Land Use Index  [–]", fontsize=8)
        cbar.ax.tick_params(labelsize=6)
        cbar.set_ticks(lu_cats)
        cbar.set_ticklabels([str(c) for c in lu_cats])

        fig.suptitle(f"{sc_label}: Land Use Index  |  Urban Metro Area",
                     fontsize=10, fontweight="bold")
        fp = save_fig(fig, "spatial_absolute", "abs7b_LU_INDEX", None)
        plt.close(fig)
        print(f" → {fp.name}")
    else:
        print(" LU_INDEX not found in coords")

    # ── Urban fraction (FRC_URB2D if available, else skip) ──────────────────
    print(f"  7b design map: urban fraction ...", end="", flush=True)
    import netCDF4 as nc_
    wrf_path = config.wrfout_path("7b")
    with nc_.Dataset(str(wrf_path), "r") as ds:
        if "FRC_URB2D" in ds.variables:
            frc = np.array(ds.variables["FRC_URB2D"][0], dtype=float)
            frc_disp = np.where(metro, frc, np.nan)
            fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            _cmap = plt.colormaps["YlOrRd"].copy()
            _cmap.set_bad(color="white", alpha=1.0)
            norm = mcolors.Normalize(vmin=0, vmax=1)
            ax.pcolormesh(lons, lats, frc_disp, cmap=_cmap, norm=norm,
                          shading="auto", rasterized=True)
            add_boundaries(ax, masks, lons, lats, lw=0.8)
            ax.set_aspect("equal")
            ax.set_xlabel("Longitude", fontsize=7); ax.set_ylabel("Latitude", fontsize=7)
            ax.tick_params(labelsize=6)
            cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=_cmap),
                                ax=ax, shrink=0.85, pad=0.02)
            cbar.set_label("Urban Fraction  [–]", fontsize=8)
            cbar.ax.tick_params(labelsize=7)
            fig.suptitle(f"{sc_label}: Urban Fraction  |  Urban Metro Area",
                         fontsize=10, fontweight="bold")
            fp = save_fig(fig, "spatial_absolute", "abs7b_FRC_URB2D", None)
            plt.close(fig)
            print(f" → {fp.name}")
        else:
            print(" FRC_URB2D not in wrfout — skipping")


# ── Daily T2 strip figure ──────────────────────────────────────────────────

def _t2_strip_figure(
    fields: list,        # list of N_DAYS (ny, nx) arrays to display
    lons: np.ndarray,
    lats: np.ndarray,
    amask: np.ndarray,
    day_labels: list,
    cmap_name: str,
    norm: mcolors.Normalize,
    cbar_label: str,
    suptitle: str,
) -> plt.Figure:
    """
    Build a 1×N_DAYS strip figure with a shared vertical colorbar on the right.
    All panels are cropped to the urban LA County extent and axis-free.
    """
    n_days  = len(fields)
    panel_w = 2.6
    panel_h = 2.8
    cbar_w  = 0.35   # inches reserved for colorbar on the right

    _cmap = plt.colormaps[cmap_name].copy()
    _cmap.set_bad(color="white", alpha=1.0)

    fig = plt.figure(figsize=(n_days * panel_w + cbar_w, panel_h + 0.55),
                     constrained_layout=False)

    # Panels span [left, bottom, plots_right, top]; colorbar in remaining strip
    left, bottom, top = 0.005, 0.04, 0.88
    plots_right = 1.0 - cbar_w / (n_days * panel_w + cbar_w) - 0.01
    cbar_left   = plots_right + 0.015
    cbar_width  = 0.025

    axes = []
    for d in range(n_days):
        x0 = left + d * (plots_right - left) / n_days
        x1 = left + (d + 1) * (plots_right - left) / n_days
        ax = fig.add_axes([x0, bottom, x1 - x0 - 0.003, top - bottom])
        axes.append(ax)

    # Crop extent: bounding box of analysis mask + small buffer
    lat_buf, lon_buf = 0.05, 0.05
    lat_min = lats[amask].min() - lat_buf
    lat_max = lats[amask].max() + lat_buf
    lon_min = lons[amask].min() - lon_buf
    lon_max = lons[amask].max() + lon_buf

    for d, ax in enumerate(axes):
        display = np.where(amask, fields[d], np.nan)
        ax.pcolormesh(lons, lats, display, cmap=_cmap, norm=norm,
                      shading="auto", rasterized=True)
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(day_labels[d], fontsize=9, fontweight="bold", pad=4)

    # Vertical colorbar on the right
    cbar_ax = fig.add_axes([cbar_left, bottom + 0.05, cbar_width, top - bottom - 0.10])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=_cmap),
                      cax=cbar_ax, orientation="vertical")
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle(suptitle, fontsize=11, fontweight="bold",
                 x=(plots_right + left) / 2, y=0.97)
    return fig


def plot_t2_daily_maps(scenario: str = "7b") -> None:
    """
    Generate two 1×10 strip figures of daily-mean T2 for *scenario*:

    Version 1 (t2_daily_maps.png):
        Absolute near-surface air temperature, shared colour limits, YlOrRd
        colormap.  Good for comparing temperature levels across days.

    Version 2 (t2_daily_maps_anomaly.png):
        Departure from each day's urban spatial mean (T2 − mean_urban(T2)).
        Diverging RdBu_r colormap, symmetric limits shared across all days.
        Reveals intra-urban spatial patterns (e.g. hot/cool corridors) that
        are masked in the absolute version by day-to-day temperature swings.

    Both figures: cropped to urban LA County, no axes, vertical colorbar
    on the right.
    Saved to: <session>/spatial_maps_LAurban/
    """
    from datetime import datetime as _dt, timedelta as _td

    apply_rcparams()

    # ── Data ───────────────────────────────────────────────────────────────
    print("  Loading absolute cache for daily T2 maps ...", end="", flush=True)
    abs_data = load_cached_absolute([scenario])
    t2_full  = abs_data[scenario]["T2"]          # (N_HOURS, ny, nx) in K

    n_days   = config.N_DAYS
    t2_daily = (t2_full.reshape(n_days, 24, *t2_full.shape[1:])
                .mean(axis=1)
                + config.KELVIN_TO_CELSIUS)       # (N_DAYS, ny, nx) in °C

    coords  = load_coords(scenario)
    lons    = coords["XLONG"]
    lats    = coords["XLAT"]
    masks   = load_masks()
    amask   = masks["analysis_mask"]
    print(" done")

    day0       = _dt(2018, 7, 1)
    day_labels = [(day0 + _td(days=d)).strftime("%-d %b") for d in range(n_days)]
    sc_label   = config.ABS_SCENARIO_LABELS.get(scenario, scenario)

    # ── Version 1: absolute temperature ────────────────────────────────────
    print("  T2 daily maps (absolute) ...", end="", flush=True)
    all_masked = np.concatenate([t2_daily[d][amask].ravel() for d in range(n_days)])
    vmin = float(np.percentile(all_masked, 1))
    vmax = float(np.percentile(all_masked, 99))
    norm_abs = mcolors.Normalize(vmin=vmin, vmax=vmax)

    fig1 = _t2_strip_figure(
        fields     = [t2_daily[d] for d in range(n_days)],
        lons=lons, lats=lats, amask=amask,
        day_labels = day_labels,
        cmap_name  = "YlOrRd",
        norm       = norm_abs,
        cbar_label = "Near-Surface Air Temperature  [°C]",
        suptitle   = (f"Daily Mean Near-Surface Air Temperature ({sc_label})  |  "
                      "Urban LA County  |  July 1–10 2018 PDT"),
    )
    fp1 = save_fig(fig1, "spatial_maps_LAurban", "t2_daily_maps", None)
    plt.close(fig1)
    print(f" saved → {fp1.name}")

    # ── Version 2: departure from daily urban spatial mean ─────────────────
    print("  T2 daily maps (spatial anomaly) ...", end="", flush=True)
    t2_anom = np.array([
        t2_daily[d] - float(np.nanmean(t2_daily[d][amask]))
        for d in range(n_days)
    ])
    anom_masked = np.concatenate([t2_anom[d][amask].ravel() for d in range(n_days)])
    vlim = float(np.percentile(np.abs(anom_masked), 99))
    norm_anom = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)

    fig2 = _t2_strip_figure(
        fields     = [t2_anom[d] for d in range(n_days)],
        lons=lons, lats=lats, amask=amask,
        day_labels = day_labels,
        cmap_name  = "RdBu_r",
        norm       = norm_anom,
        cbar_label = "T2 Departure from Daily Urban Mean  [°C]",
        suptitle   = (f"Daily T2 Spatial Anomaly ({sc_label})  |  "
                      "Urban LA County  |  July 1–10 2018 PDT"),
    )
    fp2 = save_fig(fig2, "spatial_maps_LAurban", "t2_daily_maps_anomaly", None)
    plt.close(fig2)
    print(f" saved → {fp2.name}")


# ── Multi-row T2 anomaly figure ────────────────────────────────────────────

def _daily_anomalies(arr: np.ndarray, n_days: int,
                     amask: np.ndarray,
                     kelvin_offset: float = 0.0) -> np.ndarray:
    """
    Convert a (T, ny, nx) absolute or impact array to
    (N_DAYS, ny, nx) spatial anomalies (each day minus its urban mean).

    Parameters
    ----------
    arr           : (N_HOURS, ny, nx) or (ny, nx) array
    n_days        : number of days
    amask         : boolean urban mask used to compute the spatial mean
    kelvin_offset : add before computing (use config.KELVIN_TO_CELSIUS for K→°C)
    """
    if arr.ndim == 3:
        daily = arr.reshape(n_days, 24, *arr.shape[1:]).mean(axis=1) + kelvin_offset
    else:
        daily = np.stack([arr + kelvin_offset] * n_days)   # static field
    return np.array([
        daily[d] - float(np.nanmean(daily[d][amask]))
        for d in range(n_days)
    ])


def _multirow_strip_figure(
    rows: list,           # list of (label, (N_DAYS, ny, nx) anomaly array)
    lons: np.ndarray,
    lats: np.ndarray,
    amask: np.ndarray,
    day_labels: list,
    norm: mcolors.Normalize,
    cmap_name: str,
    cbar_label: str,
    suptitle: str,
    separator_after: int = 0,
    type_labels: list = None,   # [(text, start_row, end_row), ...]
) -> plt.Figure:
    """
    Build an N_ROWS × N_DAYS grid of clean spatial anomaly panels.

    Parameters
    ----------
    rows            : list of (row_label, (N_DAYS, ny, nx) array)
    separator_after : draw a dashed horizontal rule after this row index
    type_labels     : optional list of (text, first_row, last_row) annotations
                      placed in a narrow far-left strip, spanning multiple rows
    """
    n_rows  = len(rows)
    n_days  = len(day_labels)
    panel_w = 2.0
    panel_h = 2.1
    type_w  = 0.80   # far-left strip for type annotations (wider for larger text)
    label_w = 1.45   # row-label strip (wider for larger text)
    cbar_w  = 0.55
    top_pad = 0.55
    bot_pad = 0.05

    fig_w = type_w + label_w + n_days * panel_w + cbar_w
    fig_h = top_pad + n_rows * panel_h + bot_pad

    _cmap = plt.colormaps[cmap_name].copy()
    _cmap.set_bad(color="white", alpha=1.0)

    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=False)

    # Normalised figure coordinates
    tw  = type_w  / fig_w
    lw  = label_w / fig_w
    cbw = cbar_w  / fig_w
    tp  = top_pad / fig_h
    bp  = bot_pad / fig_h
    plot_left  = tw + lw
    plot_right = 1.0 - cbw
    plot_bot   = bp
    plot_top   = 1.0 - tp

    row_h = (plot_top - plot_bot) / n_rows
    col_w = (plot_right - plot_left) / n_days

    # Crop extent
    lat_buf, lon_buf = 0.05, 0.05
    lat_min = lats[amask].min() - lat_buf
    lat_max = lats[amask].max() + lat_buf
    lon_min = lons[amask].min() - lon_buf
    lon_max = lons[amask].max() + lon_buf

    gap = 0.003

    for r, (row_label, anom_fields) in enumerate(rows):
        y0 = plot_top - (r + 1) * row_h + gap
        y1 = plot_top - r * row_h - gap

        # Row label in the label strip (right-aligned, rotated 90°)
        fig.text(tw + lw * 0.5, (y0 + y1) / 2, row_label,
                 ha="center", va="center", fontsize=13, fontweight="bold",
                 rotation=90)

        for d in range(n_days):
            x0 = plot_left + d * col_w + gap
            x1 = plot_left + (d + 1) * col_w - gap
            ax = fig.add_axes([x0, y0, x1 - x0, y1 - y0])

            display = np.where(amask, anom_fields[d], np.nan)
            ax.pcolormesh(lons, lats, display, cmap=_cmap, norm=norm,
                          shading="auto", rasterized=True)
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
            ax.set_aspect("equal")
            ax.axis("off")

            if r == 0:
                ax.set_title(day_labels[d], fontsize=12,
                             fontweight="bold", pad=4)

    # Dashed separator between rows
    if separator_after is not None:
        sep_y = plot_top - (separator_after + 1) * row_h
        line = plt.Line2D(
            [plot_left - 0.005, plot_right + 0.005],
            [sep_y, sep_y],
            transform=fig.transFigure,
            color="0.35", linewidth=1.2, linestyle="--",
            clip_on=False,
        )
        fig.add_artist(line)

    # Type annotations in the far-left strip
    if type_labels:
        for (text, r_start, r_end) in type_labels:
            y_top = plot_top - r_start * row_h
            y_bot = plot_top - (r_end + 1) * row_h
            y_mid = (y_top + y_bot) / 2
            # Bracket: vertical bar on the right edge of the type strip
            bx = tw * 0.88
            bracket = plt.Line2D(
                [bx, bx], [y_bot + gap * 2, y_top - gap * 2],
                transform=fig.transFigure,
                color="0.4", linewidth=1.0, clip_on=False,
            )
            fig.add_artist(bracket)
            # Tick marks at top and bottom of bracket
            for yy in [y_bot + gap * 2, y_top - gap * 2]:
                tick = plt.Line2D(
                    [bx - 0.008, bx], [yy, yy],
                    transform=fig.transFigure,
                    color="0.4", linewidth=1.0, clip_on=False,
                )
                fig.add_artist(tick)
            # Label text
            fig.text(tw * 0.44, y_mid, text,
                     ha="center", va="center",
                     fontsize=11, style="italic", color="0.3",
                     rotation=90)

    # Vertical colorbar
    cbar_x  = plot_right + 0.012
    cbar_ax = fig.add_axes([cbar_x, plot_bot + 0.08,
                             0.018, plot_top - plot_bot - 0.15])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=_cmap),
                      cax=cbar_ax, orientation="vertical")
    cb.set_label(cbar_label, fontsize=13)
    cb.ax.tick_params(labelsize=11)

    fig.suptitle(suptitle, fontsize=15, fontweight="bold",
                 x=(plot_left + plot_right) / 2, y=0.99)
    return fig


def plot_t2_multirow_anomaly() -> None:
    """
    Generate two multi-row daily T2 spatial anomaly figures.

    Both show 10-day strips (one column per day) of T2 departure from the
    urban spatial mean.  All rows and days share the same diverging colorbar.

    Version 1 — t2_anomaly_elements.png  (5 rows):
        No Urban (84) | Built Surfaces | Anthro Heat | Vegetation | Irrigation

    Version 2 — t2_anomaly_summary.png   (3 rows):
        No Urban (84) | Total Urbanization | TGW

    Row 1 uses the 84 absolute T2 field (anomaly of absolute temperatures).
    Remaining rows use the impact T2 field (anomaly of the daily impact).
    """
    from datetime import datetime as _dt, timedelta as _td
    from analysis.compute_impacts import load_cached_impacts

    apply_rcparams()

    print("  Loading data for T2 multi-row anomaly figures ...")
    abs_data = load_cached_absolute(["84"])
    impacts  = load_cached_impacts()

    coords = load_coords("7b")
    lons   = coords["XLONG"]
    lats   = coords["XLAT"]
    masks  = load_masks()
    amask  = masks["analysis_mask"]

    n_days = config.N_DAYS
    day0   = _dt(2018, 7, 1)
    day_labels = [(day0 + _td(days=d)).strftime("%-d %b") for d in range(n_days)]

    # ── Pre-compute anomaly arrays ──────────────────────────────────────────
    anom_84        = _daily_anomalies(abs_data["84"]["T2"],    n_days, amask,
                                      kelvin_offset=config.KELVIN_TO_CELSIUS)
    anom_built     = _daily_anomalies(impacts["built"]["T2"],  n_days, amask)
    anom_AH        = _daily_anomalies(impacts["AH"]["T2"],     n_days, amask)
    anom_veg       = _daily_anomalies(impacts["veg"]["T2"],    n_days, amask)
    anom_irrig     = _daily_anomalies(impacts["irrig"]["T2"],  n_days, amask)
    anom_total_urb = _daily_anomalies(impacts["total_urb"]["T2"], n_days, amask)
    anom_climate   = _daily_anomalies(impacts["climate"]["T2"],   n_days, amask)

    # ── Build companion CSV ─────────────────────────────────────────────────
    # For each (row, day): daily urban mean of the raw field + anomaly stats.
    # The "urban_mean" column is the actual daily value (°C for 84; ΔT °C for
    # impacts) that was subtracted to create the anomaly.  The anomaly columns
    # describe the spatial spread around that mean — useful for paper text.

    def _raw_daily_urban_mean(arr, n_d, amask, k_off=0.0):
        """Daily urban-domain mean of the raw (pre-anomaly) field."""
        if arr.ndim == 3:
            daily = arr.reshape(n_d, 24, *arr.shape[1:]).mean(axis=1) + k_off
        else:
            daily = np.stack([arr + k_off] * n_d)
        return np.array([float(np.nanmean(daily[d][amask])) for d in range(n_d)])

    row_meta = [
        # (row_label,  row_type,   anom_array,   raw_arr,                    k_off)
        ("Natural Background",   "absolute",  anom_84,        abs_data["84"]["T2"],       config.KELVIN_TO_CELSIUS),
        ("Built Surfaces",       "impact",    anom_built,     impacts["built"]["T2"],     0.0),
        ("Anthropogenic Heat",   "impact",    anom_AH,        impacts["AH"]["T2"],        0.0),
        ("Vegetation",           "impact",    anom_veg,       impacts["veg"]["T2"],       0.0),
        ("Irrigation",           "impact",    anom_irrig,     impacts["irrig"]["T2"],     0.0),
        ("Total Urbanization",   "impact",    anom_total_urb, impacts["total_urb"]["T2"], 0.0),
        ("Total thermodynamic effect", "impact", anom_climate, impacts["climate"]["T2"],  0.0),
    ]

    csv_rows = []
    for row_label, row_type, anom_arr, raw_arr, k_off in row_meta:
        raw_means = _raw_daily_urban_mean(raw_arr, n_days, amask, k_off)
        units = "°C" if row_type == "absolute" else "ΔT [°C]"
        for d in range(n_days):
            vals = anom_arr[d][amask]
            csv_rows.append({
                "row_label":         row_label,
                "row_type":          row_type,
                "day_idx":           d,
                "date":              day_labels[d],
                "units":             units,
                # Actual daily urban mean of the raw field (before anomaly)
                "urban_mean":        round(float(raw_means[d]), 4),
                # Spatial anomaly statistics (spread around that mean)
                "anom_std":          round(float(np.nanstd(vals)),             4),
                "anom_p05":          round(float(np.nanpercentile(vals,  5)),  4),
                "anom_p10":          round(float(np.nanpercentile(vals, 10)),  4),
                "anom_p25":          round(float(np.nanpercentile(vals, 25)),  4),
                "anom_p50":          round(float(np.nanpercentile(vals, 50)),  4),
                "anom_p75":          round(float(np.nanpercentile(vals, 75)),  4),
                "anom_p90":          round(float(np.nanpercentile(vals, 90)),  4),
                "anom_p95":          round(float(np.nanpercentile(vals, 95)),  4),
                "anom_min":          round(float(np.nanmin(vals)),             4),
                "anom_max":          round(float(np.nanmax(vals)),             4),
                "n_urban_cells":     int(amask.sum()),
            })
    companion_df = pd.DataFrame(csv_rows)

    # Shared symmetric limits from all panels across both versions
    all_anom_arrays = [anom_84, anom_built, anom_AH, anom_veg,
                       anom_irrig, anom_total_urb, anom_climate]
    all_vals = np.concatenate([
        a[d][amask].ravel()
        for a in all_anom_arrays
        for d in range(n_days)
    ])
    vlim = float(np.percentile(np.abs(all_vals), 99))
    norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)
    cbar_label = "T2 Departure from Daily Urban Mean  [°C]"

    period_str = "Urban LA County  |  July 1–10 2018 PDT"

    # ── Version 1: 5 rows (elements) ───────────────────────────────────────
    print("  T2 anomaly elements figure (5 rows) ...", end="", flush=True)
    rows_v1 = [
        ("Natural\nBackground",    anom_84),
        ("Built\nSurfaces",        anom_built),
        ("Anthropogenic\nHeat",    anom_AH),
        ("Vegetation",             anom_veg),
        ("Irrigation",             anom_irrig),
    ]
    type_labels_v1 = [
        ("Absolute spatial\npattern",    0, 0),
        ("Urbanization element\nimpact pattern", 1, 4),
    ]
    fig1 = _multirow_strip_figure(
        rows_v1, lons, lats, amask, day_labels, norm,
        cmap_name       = "RdBu_r",
        cbar_label      = cbar_label,
        suptitle        = (f"Daily Near-Surface Air Temperature Spatial Anomaly  |  {period_str}\n"
                           "Top row: natural background pattern  ·  "
                           "Lower rows: spatial pattern of each factor's warming/cooling impact"),
        separator_after = 0,
        type_labels     = type_labels_v1,
    )
    v1_labels = ["Natural Background", "Built Surfaces", "Anthropogenic Heat",
                 "Vegetation", "Irrigation"]
    csv_v1 = companion_df[companion_df["row_label"].isin(v1_labels)].copy()
    fp1 = save_fig(fig1, "spatial_maps_LAurban", "t2_anomaly_elements", csv_v1)
    plt.close(fig1)
    print(f" saved → {fp1.name}")

    # ── Version 2: 3 rows (summary) ────────────────────────────────────────
    print("  T2 anomaly summary figure (3 rows) ...", end="", flush=True)
    rows_v2 = [
        ("Natural\nBackground",    anom_84),
        ("Total\nUrbanization",    anom_total_urb),
        ("Total\nTherm.\neffect",    anom_climate),
    ]
    type_labels_v2 = [
        ("Absolute spatial\npattern",  0, 0),
        ("Impact spatial\npattern",    1, 2),
    ]
    fig2 = _multirow_strip_figure(
        rows_v2, lons, lats, amask, day_labels, norm,
        cmap_name       = "RdBu_r",
        cbar_label      = cbar_label,
        suptitle        = (f"Daily Near-Surface Air Temperature Spatial Anomaly  |  {period_str}\n"
                           "Top row: natural background pattern  ·  "
                           "Lower rows: spatial pattern of warming/cooling impact"),
        separator_after = 0,
        type_labels     = type_labels_v2,
    )
    v2_labels = ["Natural Background", "Total Urbanization", "Total thermodynamic effect"]
    csv_v2 = companion_df[companion_df["row_label"].isin(v2_labels)].copy()
    fp2 = save_fig(fig2, "spatial_maps_LAurban", "t2_anomaly_summary", csv_v2)
    plt.close(fig2)
    print(f" saved → {fp2.name}")


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plot_all_abs_spatial_maps()
