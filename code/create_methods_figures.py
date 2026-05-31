#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
create_methods_figures.py — Journal-quality methods overview figures.

Produces three manuscript-ready figures:
  1. methods_domains_WRF_nesting.png   — WRF-BEP three-domain nesting map
  2. methods_CONUS_TGW_context.png     — CONUS context + TGW forcing provenance
  3. methods_overview_workflow.png     — full study-design workflow

Output: outputs/methods_overview_figures/
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.gridspec as gridspec
import matplotlib.transforms as mtransforms

WORKDIR = Path(__file__).resolve().parent
OUTDIR  = WORKDIR / "outputs" / "methods_overview_figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── Cartopy imports ──────────────────────────────────────────────────────────
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── Consistent style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      9,
    "axes.linewidth": 0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":     150,
    "savefig.dpi":    300,
    "savefig.bbox":   "tight",
    "savefig.facecolor": "white",
})

# ── Domain extents (from wrfout files) ──────────────────────────────────────
# d01: 4 km outer; d02: 1.33 km middle; d03: 0.44 km inner
D01 = dict(lon0=-121.246, lon1=-112.007, lat0=31.277, lat1=38.826, dx=4.0,   nx=177, ny=177)
D02 = dict(lon0=-119.476, lon1=-116.412, lat0=32.660, lat1=35.202, dx=1.33,  nx=177, ny=177)
D03 = dict(lon0=-119.029, lon1=-116.855, lat0=33.097, lat1=34.765, dx=0.44,  nx=384, ny=339)
LA  = dict(lon0=-118.683, lon1=-117.694, lat0=33.709, lat1=34.329)  # analysis mask bbox

# ── Color palette ────────────────────────────────────────────────────────────
C_D01   = "#2166AC"   # blue
C_D02   = "#D6604D"   # orange-red
C_D03   = "#4DAC26"   # green
C_LA    = "#F1A340"   # amber highlight
C_TGW   = "#7B3294"   # purple — thermodynamic attribution
C_URB   = "#E08214"   # amber — urban attribution chain
C_ARROW = "#444444"
C_BOX   = "#F5F5F5"   # light box fill

# Flow-box colour pairs (fc, ec) used in workflow figures
C_INPUT  = ("#EAF4FB", "#1A6EA0")
C_MODEL  = ("#EEF7EE", "#2E7D32")
C_SC_URB = ("#FDF6EC", "#B55A00")
C_SC_TGW = ("#F8F0FB", "#6A1B9A")
C_OUTPUT = ("#F5F5F5", "#424242")

PROJ    = ccrs.PlateCarree()

# ── LCZ land-use colours (WRF LU_INDEX 51-60 → LCZ 1-10) ────────────────────
# Standard WUDAPT colour scheme (Demuzere et al. 2022)
LCZ_COLORS = {
    1:  "#8c0000",  # Compact high-rise
    2:  "#d10000",  # Compact mid-rise
    3:  "#ff0000",  # Compact low-rise
    4:  "#bf4040",  # Open high-rise
    5:  "#ff8080",  # Open mid-rise
    6:  "#ffcccc",  # Open low-rise
    7:  "#804000",  # Lightweight low-rise
    8:  "#cc8000",  # Large low-rise
    9:  "#ffff80",  # Sparsely built
    10: "#404040",  # Heavy industry
}
LCZ_LABELS = {
    1:  "LCZ 1 – Compact high-rise",
    2:  "LCZ 2 – Compact mid-rise",
    3:  "LCZ 3 – Compact low-rise",
    4:  "LCZ 4 – Open high-rise",
    5:  "LCZ 5 – Open mid-rise",
    6:  "LCZ 6 – Open low-rise",
    7:  "LCZ 7 – Lightweight low-rise",
    8:  "LCZ 8 – Large low-rise",
    9:  "LCZ 9 – Sparsely built",
    10: "LCZ 10 – Heavy industry",
}
C_WATER  = "#DDEEFF"   # ocean / water bodies (same as current)
C_NONURB = "#6BAB3B"   # non-urban vegetated land


def _make_lu_mesh(lu, lm):
    """
    Build (cat, cmap, norm) for ax.pcolormesh() on a WRF curvilinear grid.
    Category codes:
      0  = water  (LANDMASK==0 or LU_INDEX==17)
      1  = non-urban land
      2–11 = LCZ types 1–10  (LU_INDEX 51–60)
    """
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cat = np.ones(lu.shape, dtype=float)
    cat[(lm == 0) | (lu == 17)] = 0.0
    for lcz_n in range(1, 11):
        cat[lu == (50 + lcz_n)] = float(lcz_n + 1)
    cols = [C_WATER, C_NONURB] + [LCZ_COLORS[i] for i in range(1, 11)]
    cmap = ListedColormap(cols)
    norm = BoundaryNorm(np.arange(-0.5, 12.5, 1.0), cmap.N)
    return cat, cmap, norm


def _load_lu_from_wrfinput(path):
    """Return (lat, lon, lu_int, lm_int) arrays from a wrfinput file."""
    import netCDF4 as nc_
    with nc_.Dataset(str(path)) as ds:
        lat = np.array(ds.variables["XLAT"][0])
        lon = np.array(ds.variables["XLONG"][0])
        lu  = np.array(ds.variables["LU_INDEX"][0]).astype(int)
        lm  = np.array(ds.variables["LANDMASK"][0]).astype(int)
    return lat, lon, lu, lm


def _lcz_legend_handles():
    """Return (patches, labels) for a full 12-entry LU legend."""
    handles, labels = [], []
    handles.append(mpatches.Patch(facecolor=C_WATER,  edgecolor="0.5", lw=0.5,
                                   label="Ocean / water"))
    labels.append("Ocean / water")
    handles.append(mpatches.Patch(facecolor=C_NONURB, edgecolor="0.5", lw=0.5,
                                   label="Non-urban land"))
    labels.append("Non-urban land")
    for lcz_n in range(1, 11):
        col   = LCZ_COLORS[lcz_n]
        label = LCZ_LABELS[lcz_n]
        handles.append(mpatches.Patch(facecolor=col, edgecolor="0.5", lw=0.5,
                                       label=label))
        labels.append(label)
    return handles, labels


def _domain_rect(ax, d, edgecolor, lw=1.5, ls="-", label=None, zorder=4):
    """Draw a lat/lon bounding box on a cartopy axis."""
    import matplotlib.patches as mpa
    rect = mpa.Rectangle(
        (d["lon0"], d["lat0"]),
        d["lon1"] - d["lon0"],
        d["lat1"] - d["lat0"],
        linewidth=lw, edgecolor=edgecolor, facecolor="none",
        linestyle=ls, zorder=zorder, transform=PROJ,
        label=label,
    )
    ax.add_patch(rect)


def _add_domain_label(ax, d, text, color, fontsize=8, va="top", ha="left",
                      dx=0.0, dy=0.0):
    x = d["lon0"] + dx
    y = d["lat1"] + dy
    ax.text(x, y, text, transform=PROJ, color=color, fontsize=fontsize,
            fontweight="bold", va=va, ha=ha, zorder=6,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — WRF-BEP nesting configuration (two panels saved separately)
# ─────────────────────────────────────────────────────────────────────────────

def make_nesting_figure():
    MAINDIR_DATA = Path(
        "/global/cfs/projectdirs/m2702/Pouya/PROJECT_2021_IM3_Phase_2/"
        "STUDY_2024_Urban_Heat_LA"
    )

    # Load LU fields from wrfinput files
    try:
        lat1, lon1, lu1, lm1 = _load_lu_from_wrfinput(
            MAINDIR_DATA / "7b" / "wrfinput_d01"
        )
        cat1, cmap1, norm1 = _make_lu_mesh(lu1, lm1)
        have_d01 = True
        print("  Loaded d01 LU_INDEX.")
    except Exception as e:
        print(f"  Could not load d01 LU: {e}")
        have_d01 = False

    try:
        lat3, lon3, lu3, lm3 = _load_lu_from_wrfinput(
            MAINDIR_DATA / "7b" / "wrfinput_d03"
        )
        cat3, cmap3, norm3 = _make_lu_mesh(lu3, lm3)
        have_d03 = True
        print("  Loaded d03 LU_INDEX.")
    except Exception as e:
        print(f"  Could not load d03 LU: {e}")
        have_d03 = False

    la_ctr_lon = (LA["lon0"] + LA["lon1"]) / 2
    la_ctr_lat = (LA["lat0"] + LA["lat1"]) / 2

    # ── Panel A: Main (d01 extent, all three nested domains) ─────────────────
    fig_main = plt.figure(figsize=(10.0, 8.5))
    ax_main  = fig_main.add_axes([0.06, 0.06, 0.90, 0.88], projection=PROJ)

    buf = 0.8
    ax_main.set_extent(
        [D01["lon0"] - buf, D01["lon1"] + buf,
         D01["lat0"] - buf, D01["lat1"] + buf],
        crs=PROJ,
    )

    # Background: blue for areas outside the WRF domain (mostly Pacific).
    # Do NOT use add_feature(LAND/OCEAN) — cartopy features suppress pcolormesh.
    ax_main.set_facecolor(C_WATER)

    # LU_INDEX pcolormesh — covers the full d01 grid
    if have_d01:
        ax_main.pcolormesh(
            lon1, lat1, cat1, cmap=cmap1, norm=norm1,
            transform=PROJ, shading="nearest",
        )
    # Use edgecolor= (not color=) so facecolor stays 'none' and polygons don't repaint land
    ax_main.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#555555", facecolor="none", zorder=3)
    ax_main.add_feature(cfeature.BORDERS,   linewidth=0.5, edgecolor="#888888", facecolor="none", zorder=3)
    ax_main.add_feature(cfeature.STATES,    linewidth=0.4, edgecolor="#AAAAAA", facecolor="none", zorder=3)

    gl = ax_main.gridlines(linewidth=0.25, color="gray", alpha=0.4,
                            draw_labels=True, x_inline=False, y_inline=False)
    gl.top_labels   = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 21}
    gl.ylabel_style = {"size": 21}

    _domain_rect(ax_main, D01, C_D01,   lw=2.0, zorder=5)
    _domain_rect(ax_main, D02, C_D02,   lw=2.0, zorder=5)
    _domain_rect(ax_main, D03, "black", lw=2.0, zorder=5)   # d03 → solid black

    _add_domain_label(ax_main, D01, "d01  (4.00 km)", C_D01,   fontsize=27, dy=0.12)
    _add_domain_label(ax_main, D02, "d02  (1.33 km)", C_D02,   fontsize=24, dy=0.12)
    _add_domain_label(ax_main, D03, "d03  (0.44 km)", "black", fontsize=23, dy=0.1)

    ax_main.set_title("Nested WRF-BEP domains over Southern California", fontsize=22,
                      fontweight="bold", pad=8)

    out_main = OUTDIR / "methods_domains_WRF_nesting_main.png"
    fig_main.savefig(out_main, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig_main)
    print(f"  Saved → {out_main.name}")

    # ── Panel B: Zoom (d03 extent, LCZ land-use + LA County mask) ────────────
    fig_zoom = plt.figure(figsize=(8.5, 9.5))
    ax_zoom  = fig_zoom.add_axes([0.08, 0.22, 0.88, 0.72], projection=PROJ)

    buf2 = 0.08
    ax_zoom.set_extent(
        [D03["lon0"] - buf2, D03["lon1"] + buf2,
         D03["lat0"] - buf2, D03["lat1"] + buf2],
        crs=PROJ,
    )

    # Same pattern: blue background, no add_feature calls for LAND/OCEAN.
    ax_zoom.set_facecolor(C_WATER)

    if have_d03:
        ax_zoom.pcolormesh(
            lon3, lat3, cat3, cmap=cmap3, norm=norm3,
            transform=PROJ, shading="nearest",
        )

    ax_zoom.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#444444", facecolor="none", zorder=3)
    ax_zoom.add_feature(cfeature.STATES,    linewidth=0.5, edgecolor="#888888", facecolor="none", zorder=3)

    gl2 = ax_zoom.gridlines(linewidth=0.2, color="gray", alpha=0.4,
                             draw_labels=True, x_inline=False, y_inline=False)
    gl2.top_labels   = False
    gl2.right_labels = False
    gl2.xlabel_style = {"size": 13}
    gl2.ylabel_style = {"size": 13}

    _domain_rect(ax_zoom, D03, "black", lw=2.0, zorder=5)   # d03 → solid black

    # Actual LA County urban analysis mask boundary ──────────────────────────
    # Strategy: run contour on a plain Axes (grid-index space) to get paths,
    # then convert row/col indices → lon/lat via bilinear interpolation and
    # draw with ax.plot() so path_effects work without cartopy's ContourSet API.
    C_MASK_LINE = "black"
    try:
        from scipy.ndimage import gaussian_filter as _gf
        sys.path.insert(0, str(WORKDIR))
        from utils.masks import load_masks as _load_masks
        _masks = _load_masks()
        amask_f = _masks["analysis_mask"].astype(float)
        amask_smooth = _gf(amask_f, sigma=2.0)

        # Contour in grid-index space (plain Axes, no cartopy)
        _fig_tmp, _ax_tmp = plt.subplots()
        _cs = _ax_tmp.contour(amask_smooth, levels=[0.5])
        _paths = _cs.get_paths()
        plt.close(_fig_tmp)

        ny, nx = lat3.shape
        for _path in _paths:
            cols_f = np.clip(_path.vertices[:, 0], 0, nx - 1 - 1e-9)
            rows_f = np.clip(_path.vertices[:, 1], 0, ny - 1 - 1e-9)
            ri = rows_f.astype(int)
            ci = cols_f.astype(int)
            rf = rows_f - ri
            cf = cols_f - ci
            _lons = (lon3[ri,   ci  ] * (1-rf)*(1-cf) +
                     lon3[ri+1, ci  ] * rf    *(1-cf) +
                     lon3[ri,   ci+1] * (1-rf)* cf    +
                     lon3[ri+1, ci+1] * rf    * cf)
            _lats = (lat3[ri,   ci  ] * (1-rf)*(1-cf) +
                     lat3[ri+1, ci  ] * rf    *(1-cf) +
                     lat3[ri,   ci+1] * (1-rf)* cf    +
                     lat3[ri+1, ci+1] * rf    * cf)
            ax_zoom.plot(
                _lons, _lats, "--",
                color=C_MASK_LINE, linewidth=2.2,
                transform=PROJ, zorder=8,
                path_effects=[pe.withStroke(linewidth=4.5, foreground="white")],
            )

        # Label anchored to the top-left of the mask extent
        _lons_m = lon3[_masks["analysis_mask"]]
        _lats_m = lat3[_masks["analysis_mask"]]
        ax_zoom.text(
            _lons_m.min() + 0.02, _lats_m.max() + 0.025,
            "Los Angeles County\nanalysis domain",
            transform=PROJ, color=C_MASK_LINE, fontsize=16, fontweight="bold",
            va="bottom", ha="left", zorder=9,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        )
        print("  Analysis mask boundary contour drawn.")
    except Exception as e:
        print(f"  Could not draw mask contour ({e}); falling back to rectangle.")
        _domain_rect(ax_zoom, LA, "black", lw=2.2, ls="--", zorder=6)
        ax_zoom.text(
            LA["lon0"] + 0.02, LA["lat1"] + 0.015,
            "Los Angeles County\nanalysis domain",
            transform=PROJ, color="black", fontsize=16, fontweight="bold",
            va="bottom", ha="left", zorder=8,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )

    ax_zoom.text(
        D03["lon0"] + 0.02, D03["lat1"] + 0.015,
        "d03 inner domain",
        transform=PROJ, color="black", fontsize=16, fontweight="bold",
        va="bottom", ha="left", zorder=8,
        path_effects=[pe.withStroke(linewidth=2, foreground="white")],
    )

    ax_zoom.set_title("d03 inner domain with LA County analysis mask", fontsize=17,
                      fontweight="bold", pad=8)

    # LCZ legend below the map (in figure space)
    lcz_handles, lcz_labels = _lcz_legend_handles()
    ax_zoom.legend(
        handles=lcz_handles, labels=lcz_labels,
        loc="upper center", bbox_to_anchor=(0.5, -0.04),
        ncol=3, fontsize=14, framealpha=0.95, edgecolor="0.6",
        borderpad=0.7, handlelength=1.4, handleheight=1.0,
        columnspacing=1.0, handletextpad=0.5,
    )

    out_zoom = OUTDIR / "methods_domains_WRF_nesting_zoom.png"
    fig_zoom.savefig(out_zoom, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig_zoom)
    print(f"  Saved → {out_zoom.name}")

    return out_main, out_zoom


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1c — CONUS context map with LU_INDEX coloring
# ─────────────────────────────────────────────────────────────────────────────

def _mask_contour_paths(mask_float, lat, lon, sigma=1.5):
    """
    Return a list of (lons, lats) arrays tracing the boundary of a 2-D binary
    mask, by running contour in grid-index space then bilinear-interpolating
    to geographic coordinates.
    """
    from scipy.ndimage import gaussian_filter as _gf
    smooth = _gf(mask_float, sigma=sigma)
    _f, _a = plt.subplots()
    _cs    = _a.contour(smooth, levels=[0.5])
    _paths = _cs.get_paths()
    plt.close(_f)

    ny, nx = lat.shape
    results = []
    for _p in _paths:
        cols_f = np.clip(_p.vertices[:, 0], 0, nx - 1 - 1e-9)
        rows_f = np.clip(_p.vertices[:, 1], 0, ny - 1 - 1e-9)
        ri = rows_f.astype(int);  ci = cols_f.astype(int)
        rf = rows_f - ri;         cf = cols_f - ci
        lons = (lon[ri,   ci  ]*(1-rf)*(1-cf) + lon[ri+1, ci  ]*rf*(1-cf) +
                lon[ri,   ci+1]*(1-rf)*cf      + lon[ri+1, ci+1]*rf*cf)
        lats = (lat[ri,   ci  ]*(1-rf)*(1-cf) + lat[ri+1, ci  ]*rf*(1-cf) +
                lat[ri,   ci+1]*(1-rf)*cf      + lat[ri+1, ci+1]*rf*cf)
        results.append((lons, lats))
    return results


def make_conus_lu_figure():
    """
    CONUS-extent map using the same LU_INDEX colour scheme as the nesting
    panels.  The d01 domain is filled with its actual land-use data; the rest
    of the CONUS is coloured with cartopy (green land / blue ocean).
    The d01 boundary is drawn as a dashed black line.
    """
    MAINDIR_DATA = Path(
        "/global/cfs/projectdirs/m2702/Pouya/PROJECT_2021_IM3_Phase_2/"
        "STUDY_2024_Urban_Heat_LA"
    )

    # Load d01 LU_INDEX
    try:
        lat1, lon1, lu1, lm1 = _load_lu_from_wrfinput(
            MAINDIR_DATA / "7b" / "wrfinput_d01"
        )
        cat1, cmap1, norm1 = _make_lu_mesh(lu1, lm1)
        have_d01 = True
    except Exception as e:
        print(f"  Could not load d01 LU: {e}")
        have_d01 = False

    CONUS_EXTENT = [-128, -65, 23, 52]

    fig = plt.figure(figsize=(14, 7.5))
    ax  = fig.add_axes([0.04, 0.06, 0.92, 0.88], projection=PROJ)
    ax.set_extent(CONUS_EXTENT, crs=PROJ)

    # ── Background outside d01 ────────────────────────────────────────────────
    # Green land / blue ocean — achieved without polygon-fill features (which
    # suppress pcolormesh).  We use set_facecolor for land and rely on OCEAN
    # drawn with facecolor only (no edgecolor/color= which causes the bug).
    ax.set_facecolor(C_NONURB)   # non-urban green for all outside-d01 land
    # OCEAN drawn carefully: facecolor kwarg only, no color= override
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "ocean", "50m"),
        facecolor=C_WATER, edgecolor="none", zorder=0,
    )

    # ── d01 LU_INDEX pcolormesh ───────────────────────────────────────────────
    if have_d01:
        ax.pcolormesh(
            lon1, lat1, cat1, cmap=cmap1, norm=norm1,
            transform=PROJ, shading="nearest", zorder=1,
        )

    # ── Boundaries (edgecolor= only, facecolor='none') ────────────────────────
    ax.add_feature(cfeature.COASTLINE, linewidth=1.5,  edgecolor="#333333", facecolor="none", zorder=3)
    ax.add_feature(cfeature.BORDERS,   linewidth=1.8,  edgecolor="#555555", facecolor="none", zorder=3)
    ax.add_feature(cfeature.STATES,    linewidth=1.1,  edgecolor="#777777", facecolor="none", zorder=3)

    gl = ax.gridlines(linewidth=0.2, color="gray", alpha=0.35,
                      draw_labels=True, x_inline=False, y_inline=False)
    gl.top_labels   = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 14}
    gl.ylabel_style = {"size": 14}

    # ── d01 boundary: solid C_D01 ─────────────────────────────────────────────
    import matplotlib.patches as mpa
    d01_rect = mpa.Rectangle(
        (D01["lon0"], D01["lat0"]),
        D01["lon1"] - D01["lon0"], D01["lat1"] - D01["lat0"],
        linewidth=2.5, edgecolor=C_D01, facecolor="none",
        linestyle="-", zorder=6, transform=PROJ,
    )
    ax.add_patch(d01_rect)
    ax.text(
        D01["lon0"] + 0.15, D01["lat1"] + 0.25,
        "WRF-BEP d01", color=C_D01, fontsize=17, fontweight="bold",
        transform=PROJ, va="bottom", ha="left", zorder=7,
        path_effects=[pe.withStroke(linewidth=2, foreground="white")],
    )

    ax.set_title(
        "CONUS forcing domain for TGW perturbations and d01 boundary conditions",
        fontsize=20, fontweight="bold", pad=8,
    )

    out = OUTDIR / "methods_CONUS_domain_LU.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — CONUS TGW context
# ─────────────────────────────────────────────────────────────────────────────

def make_conus_tgw_figure():
    fig = plt.figure(figsize=(11, 5.5))

    # Left: CONUS map; right: annotation panel explaining TGW chain
    ax_map  = fig.add_axes([0.03, 0.06, 0.60, 0.88], projection=PROJ)
    ax_ann  = fig.add_axes([0.66, 0.08, 0.32, 0.84])
    ax_ann.axis("off")

    # ── CONUS map ────────────────────────────────────────────────────────────
    CONUS_EXTENT = [-128, -65, 24, 52]
    ax_map.set_extent(CONUS_EXTENT, crs=PROJ)

    ax_map.add_feature(cfeature.LAND,      facecolor="#F5F3EE", zorder=0)
    ax_map.add_feature(cfeature.OCEAN,     facecolor="#DDEEFF", zorder=0)
    ax_map.add_feature(cfeature.LAKES,     facecolor="#DDEEFF", linewidth=0.3, zorder=1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.7, color="#777777", zorder=2)
    ax_map.add_feature(cfeature.BORDERS,   linewidth=0.6, color="#AAAAAA", zorder=2)
    ax_map.add_feature(cfeature.STATES,    linewidth=0.35, color="#CCCCCC", zorder=2)
    gl = ax_map.gridlines(linewidth=0.2, color="gray", alpha=0.35,
                           draw_labels=True, x_inline=False, y_inline=False)
    gl.top_labels   = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 7}
    gl.ylabel_style = {"size": 7}

    # ERA5 boundary forcing arrows from edges
    arrow_kw = dict(transform=PROJ, zorder=5, color="#5B8DB8", linewidth=1.2,
                    arrowstyle="-|>", mutation_scale=12,
                    connectionstyle="arc3,rad=0.")

    for (x0, y0, x1, y1) in [(-126, 36, -122.5, 35.5),
                               (-66, 36, -122.0+46, 35.5),
                               (-100, 26, -100, 32.0)]:
        try:
            ax_map.annotate("", xy=(x1, y1), xytext=(x0, y0),
                            xycoords=PROJ._as_mpl_transform(ax_map),
                            textcoords=PROJ._as_mpl_transform(ax_map),
                            arrowprops=dict(arrowstyle="-|>", color="#5B8DB8",
                                            lw=1.5, mutation_scale=14))
        except Exception:
            pass

    # Add ERA5 label
    ax_map.text(-127, 40, "ERA5 reanalysis\n+ piControl TGW\ndeltas (Δtas, Δhurs, Δtos)",
                transform=PROJ, fontsize=8, color="#2166AC", fontweight="bold",
                ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#2166AC",
                          lw=0.8, alpha=0.90))

    # d01 domain
    _domain_rect(ax_map, D01, C_D01, lw=2.5, zorder=6)
    ax_map.text(D01["lon0"] + 0.2, D01["lat1"] + 0.3,
                "WRF d01  (4 km)",
                transform=PROJ, color=C_D01, fontsize=8.5, fontweight="bold",
                va="bottom", ha="left", zorder=8,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    # d03 domain (small filled highlight)
    _domain_rect(ax_map, D03, C_D03, lw=2.0, zorder=7)

    # LA star marker
    la_ctr_lon = (LA["lon0"] + LA["lon1"]) / 2
    la_ctr_lat = (LA["lat0"] + LA["lat1"]) / 2
    ax_map.plot(la_ctr_lon, la_ctr_lat, "*", ms=12, color=C_LA,
                markeredgecolor="white", markeredgewidth=0.6,
                transform=PROJ, zorder=9)
    ax_map.text(la_ctr_lon + 0.3, la_ctr_lat - 0.35,
                "Los Angeles", transform=PROJ,
                fontsize=8, fontweight="bold", color=C_LA, zorder=9,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    ax_map.set_title("TGW Forcing Context: CONUS Domain", fontsize=11,
                     fontweight="bold", pad=8)

    # ── Annotation panel: TGW forcing chain ─────────────────────────────────
    # Draw a simple vertical flow diagram
    ax_ann.set_xlim(0, 1); ax_ann.set_ylim(0, 1)

    boxes = [
        (0.50, 0.89, "CMIP6 piControl ensemble",     "#EAF2FB", "#2166AC"),
        (0.50, 0.72, "Thermodynamic deltas\n(Δtas, Δhurs, Δtos)",  "#EAF2FB", "#2166AC"),
        (0.50, 0.54, "ERA5 reanalysis\nboundary conditions",       "#F0F7EE", "#4DAC26"),
        (0.50, 0.36, "ERA5 + TGW perturbation\n→ WRF lateral BCs", "#FDF6EC", "#E08214"),
        (0.50, 0.17, "WRF-BEP\nLA urban simulations",              "#F9F0FF", "#7B3294"),
    ]
    bw, bh = 0.82, 0.095

    for (cx, cy, text, fc, ec) in boxes:
        rect = FancyBboxPatch(
            (cx - bw/2, cy - bh/2), bw, bh,
            boxstyle="round,pad=0.025",
            facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3,
        )
        ax_ann.add_patch(rect)
        ax_ann.text(cx, cy, text, ha="center", va="center",
                    fontsize=8.2, fontweight="bold", color=ec, zorder=4,
                    multialignment="center")

    # Arrows between boxes
    for i in range(len(boxes) - 1):
        cy_top  = boxes[i][1]   - bh/2 - 0.005
        cy_bot  = boxes[i+1][1] + bh/2 + 0.005
        ax_ann.annotate("", xy=(0.5, cy_bot), xytext=(0.5, cy_top),
                        arrowprops=dict(arrowstyle="-|>", color=C_ARROW,
                                        lw=1.4, mutation_scale=12))

    # Side labels
    side_labels = [
        (0.02, boxes[0][1], "Forcing\nprovenance", "#2166AC"),
        (0.02, boxes[2][1], "Meteorological\nbase", "#4DAC26"),
        (0.02, boxes[4][1], "Urban\nsimulations",  "#7B3294"),
    ]
    for (x, y, txt, col) in side_labels:
        ax_ann.text(x, y, txt, ha="left", va="center",
                    fontsize=7, color=col, style="italic")

    ax_ann.set_title("TGW Forcing Chain", fontsize=10,
                     fontweight="bold", pad=6, x=0.5, y=1.0)

    out = OUTDIR / "methods_CONUS_TGW_context.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — Overview workflow (v1: flowchart)
# ─────────────────────────────────────────────────────────────────────────────

def _flow_box(ax, cx, cy, text, fc, ec, bw=0.16, bh=0.07, fontsize=8.5, zorder=3):
    rect = FancyBboxPatch(
        (cx - bw/2, cy - bh/2), bw, bh,
        boxstyle="round,pad=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=zorder,
    )
    ax.add_patch(rect)
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=ec, zorder=zorder+1,
            multialignment="center", linespacing=1.3)


def _arrow(ax, x0, y0, x1, y1, color=C_ARROW, lw=1.3, rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=11,
                                connectionstyle=f"arc3,rad={rad}"))


def _section_label(ax, x, y, text, color="#333333"):
    ax.text(x, y, text, ha="center", va="bottom",
            fontsize=8, color=color, fontweight="bold",
            style="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color,
                      lw=0.7, alpha=0.85))


def make_workflow_figure_v1():
    """
    Flowchart layout:
      Column A (inputs) → Column B (WRF model) → Column C (scenarios) → Column D (outputs)

    Urban factor row and TGW row are visually separated in Column C.
    """
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")

    # ── Section headers ───────────────────────────────────────────────────────
    for (x, y, txt, col) in [
        (0.08, 0.97, "A — Inputs",         C_INPUT[1]),
        (0.35, 0.97, "B — Model Setup",    C_MODEL[1]),
        (0.625, 0.97, "C — Experiments",  "#555555"),
        (0.90, 0.97, "D — Outputs",       C_OUTPUT[1]),
    ]:
        ax.text(x, y, txt, ha="center", va="top", fontsize=9.5, fontweight="bold",
                color=col, style="italic")

    # Vertical dividers
    for x_div in [0.175, 0.505, 0.77]:
        ax.axvline(x_div, 0.01, 0.95, color="#DDDDDD", lw=0.8, zorder=0)

    # ── A: Inputs (left column) ───────────────────────────────────────────────
    inp_x = 0.08
    inputs_urb = [
        ("Urban\nmorphology",  0.83),
        ("Vegetation &\ngreening",  0.70),
        ("Irrigation",         0.57),
        ("Anthropogenic\nheat (AH)",0.44),
    ]
    for txt, y in inputs_urb:
        _flow_box(ax, inp_x, y, txt, *C_INPUT, bw=0.13, bh=0.065)

    # TGW input (different colour)
    _flow_box(ax, inp_x, 0.22, "TGW deltas\n(piControl CMIP6)", *C_SC_TGW, bw=0.13, bh=0.065)
    _flow_box(ax, inp_x, 0.10, "ERA5 boundary\nconditions",       *C_MODEL,  bw=0.13, bh=0.065)

    # Label groupings
    ax.text(inp_x - 0.065, 0.635, "Urban\nfactors", ha="center", va="center",
            fontsize=7.5, color=C_INPUT[1], style="italic", rotation=90)
    ax.plot([inp_x - 0.052, inp_x - 0.052], [0.44 - 0.035, 0.83 + 0.035],
            color=C_INPUT[1], lw=1.0, solid_capstyle="round")

    ax.text(inp_x - 0.065, 0.16, "Climate\nforcing", ha="center", va="center",
            fontsize=7.5, color=C_SC_TGW[1], style="italic", rotation=90)
    ax.plot([inp_x - 0.052, inp_x - 0.052], [0.10 - 0.035, 0.22 + 0.035],
            color=C_SC_TGW[1], lw=1.0, solid_capstyle="round")

    # ── B: Model (centre-left) ────────────────────────────────────────────────
    mod_x = 0.33
    _flow_box(ax, mod_x, 0.75, "WRF-BEP\nurban canopy model",   *C_MODEL, bw=0.145, bh=0.075)
    _flow_box(ax, mod_x, 0.58, "3-domain nesting\nd01 (4 km) → d02 (1.33 km)\n→ d03 (0.44 km)",
              *C_MODEL, bw=0.155, bh=0.09, fontsize=7.5)
    _flow_box(ax, mod_x, 0.40, "LA County\nanalysis mask\n(14 070 urban cells)",
              *C_MODEL, bw=0.145, bh=0.08, fontsize=7.5)

    # Arrow: model → scenarios
    _arrow(ax, mod_x + 0.078, 0.58, mod_x + 0.158, 0.58, color=C_MODEL[1])

    # Arrows within model column
    _arrow(ax, mod_x, 0.75 - 0.04, mod_x, 0.58 + 0.05, color=C_MODEL[1])
    _arrow(ax, mod_x, 0.58 - 0.05, mod_x, 0.40 + 0.04, color=C_MODEL[1])

    # Input → model arrows
    for (_, y) in inputs_urb:
        _arrow(ax, inp_x + 0.065, y, mod_x - 0.073, 0.75, color=C_INPUT[1], rad=-0.1)
    _arrow(ax, inp_x + 0.065, 0.22, mod_x - 0.073, 0.40, color=C_SC_TGW[1])
    _arrow(ax, inp_x + 0.065, 0.10, mod_x - 0.073, 0.40, color=C_MODEL[1])

    # ── C: Scenarios ──────────────────────────────────────────────────────────
    sc_x   = 0.625

    # --- Urban factor buildup (top) ---
    sc_urb_y = [0.88, 0.76, 0.64, 0.52, 0.40]
    sc_urb   = ["NU\n(No Urban)",
                "B\n(+ Built Surfaces)",
                "BAH\n(+ Anthropogenic Heat)",
                "BAHV\n(+ Vegetation)",
                "BAHVI\n(+ Irrigation)"]

    for i, (txt, y) in enumerate(zip(sc_urb, sc_urb_y)):
        _flow_box(ax, sc_x, y, txt, *C_SC_URB, bw=0.14, bh=0.075, fontsize=7.8)
        if i > 0:
            _arrow(ax, sc_x, sc_urb_y[i-1] - 0.040, sc_x, y + 0.040, color=C_URB)

    # Arrow: model → first urban scenario
    _arrow(ax, mod_x + 0.078, 0.58, sc_x - 0.07, sc_urb_y[0], color=C_MODEL[1], rad=-0.2)

    # Section label: urban attribution
    _section_label(ax, sc_x - 0.115, sc_urb_y[0] + 0.045,
                   "Urban-factor\nattribution", C_URB)

    # --- TGW scenarios (bottom, branching from BAHVI) ---
    sc_tgw_y  = [0.22, 0.10]
    sc_tgw    = ["BAHVI-PIA\n(preindustrial atm.)",
                 "BAHVI-PI\n(preindustrial atm. + SST)"]
    tgw_offsets = [-0.085, 0.085]  # left/right of BAHVI

    # BAHVI at top of TGW branch
    bahvi_tgw_y = 0.34
    _flow_box(ax, sc_x, bahvi_tgw_y, "BAHVI\n(TGW reference)", *C_SC_TGW, bw=0.14, bh=0.07)
    _arrow(ax, sc_x, sc_urb_y[-1] - 0.040, sc_x, bahvi_tgw_y + 0.038, color=C_SC_TGW[1])

    for i, (txt, y) in enumerate(zip(sc_tgw, sc_tgw_y)):
        xpos = sc_x + tgw_offsets[i]
        _flow_box(ax, xpos, y, txt, *C_SC_TGW, bw=0.125, bh=0.07, fontsize=7.5)
        _arrow(ax, sc_x, bahvi_tgw_y - 0.038, xpos, y + 0.038, color=C_SC_TGW[1])

    # TGW bracket annotation
    _section_label(ax, sc_x + 0.135, bahvi_tgw_y + 0.02,
                   "Thermodynamic\nattribution (TGW)", C_TGW)

    # TGW decomposition note
    ax.text(sc_x, 0.01,
            "TGW_TOTAL = BAHVI − BAHVI-PI\n"
            "ATM_ONLY = BAHVI − BAHVI-PIA  |  SST_ONLY = BAHVI-PIA − BAHVI-PI",
            ha="center", va="bottom", fontsize=7.0, color=C_SC_TGW[1],
            style="italic",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8F0FB", ec=C_SC_TGW[1],
                      lw=0.7, alpha=0.9))

    # ── D: Outputs (right column) ─────────────────────────────────────────────
    out_x = 0.905
    outputs = [
        ("T₂, TSK\n(air & surface temp.)", 0.83),
        ("Turbulent &\nradiative fluxes",   0.70),
        ("PBL height\n& wind",             0.57),
        ("Spatial /\ndiurnal patterns",    0.44),
        ("Heat exposure\nmetrics",          0.31),
    ]
    for txt, y in outputs:
        _flow_box(ax, out_x, y, txt, *C_OUTPUT, bw=0.135, bh=0.065, fontsize=7.8)

    # Scenario → output arrows (from BAHVI and both TGW nodes)
    for y_sc in [sc_urb_y[-1], sc_urb_y[0]]:
        _arrow(ax, sc_x + 0.070, y_sc, out_x - 0.068, 0.57, color=C_ARROW, rad=0.0)
    for i, y_tgw in enumerate(sc_tgw_y):
        _arrow(ax, sc_x + tgw_offsets[i] + 0.063, y_tgw,
               out_x - 0.068, 0.44, color=C_ARROW, rad=0.0)

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.set_title(
        "Study Design Overview: WRF-BEP Urban Factor Attribution + TGW Decomposition",
        fontsize=12, fontweight="bold", pad=12, y=1.01,
    )

    out = OUTDIR / "methods_overview_workflow_v1.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3v2 — Overview workflow (cleaner, two-panel horizontal split)
# ─────────────────────────────────────────────────────────────────────────────

def make_workflow_figure_v2():
    """
    Cleaner two-panel layout:
    Left panel  (60% width): scenario ladder + TGW decomposition
    Right panel (40% width): input factors | outputs | analysis types

    The scenario ladder is the centrepiece — show it large and clearly.
    """
    fig = plt.figure(figsize=(16, 8.5))

    # --- Left panel: scenario design ---
    ax_sc = fig.add_axes([0.02, 0.05, 0.55, 0.90])
    ax_sc.set_xlim(0, 1); ax_sc.set_ylim(0, 1)
    ax_sc.axis("off")

    # --- Right panel: inputs / outputs ---
    ax_io = fig.add_axes([0.60, 0.05, 0.38, 0.90])
    ax_io.set_xlim(0, 1); ax_io.set_ylim(0, 1)
    ax_io.axis("off")

    # ─── Left: Scenario ladder ─────────────────────────────────────────────
    ax_sc.set_title("Experiment Design", fontsize=12, fontweight="bold",
                    pad=8, loc="left", x=0.04)

    # Urban factor buildup (vertical ladder)
    lad_x   = 0.38
    lad_y   = [0.90, 0.78, 0.66, 0.54, 0.42]
    lad_sc  = [
        ("NU",        "Natural Background\n(no urban form, no climate)"),
        ("B",         "+ Built Surfaces"),
        ("BAH",       "+ Anthropogenic Heat"),
        ("BAHV",      "+ Vegetation"),
        ("BAHVI",     "+ Irrigation  [urban reference]"),
    ]
    bw_l, bh_l = 0.54, 0.076

    for i, ((code, desc), y) in enumerate(zip(lad_sc, lad_y)):
        # Code box (left, darker)
        code_fc = "#FEF3E2" if i < 4 else "#FDEBD0"
        code_ec = C_URB
        cx_code = lad_x - bw_l * 0.5 + 0.065
        cx_desc = lad_x + 0.04
        bw_code = 0.10
        bw_desc = bw_l - bw_code - 0.005

        _flow_box(ax_sc, cx_code, y, code, code_fc, code_ec,
                  bw=bw_code, bh=bh_l - 0.005, fontsize=11)
        _flow_box(ax_sc, cx_desc + bw_desc * 0.5 - 0.01, y, desc,
                  "#FEFAF5", code_ec, bw=bw_desc, bh=bh_l - 0.005, fontsize=8.0)

        if i > 0:
            _arrow(ax_sc, cx_code, lad_y[i-1] - bh_l/2 + 0.002,
                   cx_code, y + bh_l/2 - 0.002, color=C_URB, lw=1.6)

    # Bracket for urban factor group
    bx_x = 0.03
    ax_sc.plot([bx_x, bx_x], [lad_y[-1] - bh_l/2, lad_y[0] + bh_l/2],
               color=C_URB, lw=1.2, solid_capstyle="round")
    ax_sc.plot([bx_x, bx_x + 0.015], [lad_y[-1] - bh_l/2, lad_y[-1] - bh_l/2],
               color=C_URB, lw=1.2)
    ax_sc.plot([bx_x, bx_x + 0.015], [lad_y[0] + bh_l/2, lad_y[0] + bh_l/2],
               color=C_URB, lw=1.2)
    ax_sc.text(bx_x - 0.01, (lad_y[0] + lad_y[-1]) / 2,
               "Urban-factor\nattribution",
               ha="right", va="center", fontsize=8, color=C_URB,
               style="italic", rotation=90)

    # ─── TGW decomposition (lower portion of left panel) ────────────────────
    tgw_top_y = 0.30

    # Divider
    ax_sc.plot([0.01, 0.99], [tgw_top_y + 0.05, tgw_top_y + 0.05],
               color="#BBBBBB", lw=0.8, ls="--")
    ax_sc.text(0.5, tgw_top_y + 0.06,
               "Thermodynamic Attribution (TGW decomposition)",
               ha="center", va="bottom", fontsize=9, color=C_TGW,
               fontweight="bold", style="italic")

    # BAHVI as present-day reference (same urban)
    bahvi_ref_y = tgw_top_y
    _flow_box(ax_sc, lad_x - 0.03, bahvi_ref_y,
              "BAHVI\n(CMIP6 present-day climate)",
              "#F5EEF8", C_TGW, bw=0.38, bh=0.07)

    _arrow(ax_sc, lad_x - 0.03 + 0.12, lad_y[-1] - bh_l/2,
           lad_x - 0.03 + 0.12, bahvi_ref_y + 0.037, color=C_TGW, lw=1.4)

    # Two piControl branches
    tgw_nodes = [
        (0.23, 0.16, "BAHVI-PIA",   "preindustrial\natmosphere\n(present-day SST)"),
        (0.60, 0.16, "BAHVI-PI",    "preindustrial\natmosphere\n+ SST"),
    ]
    for (cx, cy, code, desc) in tgw_nodes:
        _flow_box(ax_sc, cx, cy, code, "#EDE7F6", C_TGW, bw=0.19, bh=0.07, fontsize=8.5)
        _flow_box(ax_sc, cx, cy - 0.09, desc, "#F9F4FF", C_TGW, bw=0.19, bh=0.065, fontsize=7.5)
        _arrow(ax_sc, lad_x - 0.03, bahvi_ref_y - 0.038,
               cx, cy + 0.038, color=C_TGW, lw=1.4)

    # Decomposition equations at bottom
    ax_sc.text(0.5, 0.03,
               "TGW_TOTAL = BAHVI − BAHVI-PI         "
               "ATM_ONLY = BAHVI − BAHVI-PIA         "
               "SST_ONLY = BAHVI-PIA − BAHVI-PI",
               ha="center", va="bottom", fontsize=7.5, color=C_TGW,
               style="italic",
               bbox=dict(boxstyle="round,pad=0.3", fc="#F5EEF8", ec=C_TGW,
                         lw=0.8, alpha=0.92))

    # TGW bracket
    tbx = 0.02
    ax_sc.plot([tbx, tbx], [0.09, tgw_top_y + 0.04], color=C_TGW, lw=1.2)
    ax_sc.plot([tbx, tbx + 0.015], [0.09, 0.09], color=C_TGW, lw=1.2)
    ax_sc.plot([tbx, tbx + 0.015], [tgw_top_y + 0.04, tgw_top_y + 0.04], color=C_TGW, lw=1.2)
    ax_sc.text(tbx - 0.01, (0.09 + tgw_top_y + 0.04) / 2,
               "Thermodynamic\nattribution",
               ha="right", va="center", fontsize=8, color=C_TGW,
               style="italic", rotation=90)

    # ─── Right: Inputs / Model / Outputs ──────────────────────────────────
    ax_io.set_title("Inputs  ·  Model  ·  Outputs", fontsize=12, fontweight="bold",
                    pad=8, loc="left", x=0.04)

    # Inputs top section
    ax_io.text(0.5, 0.97, "Inputs", ha="center", va="top",
               fontsize=10, color=C_INPUT[1], fontweight="bold")
    inp_items = [
        ("Urban morphology",    0.90),
        ("Vegetation",          0.82),
        ("Irrigation",          0.74),
        ("Anthropogenic heat",  0.66),
        ("TGW deltas (CMIP6)", 0.58),
        ("ERA5 lateral BCs",    0.50),
    ]
    for txt, y in inp_items:
        col = C_SC_TGW[1] if "TGW" in txt else (C_MODEL[1] if "ERA5" in txt else C_INPUT[1])
        fc  = "#F8F0FB" if "TGW" in txt else ("#EEF7EE" if "ERA5" in txt else "#EAF4FB")
        _flow_box(ax_io, 0.5, y, txt, fc, col, bw=0.72, bh=0.052, fontsize=8.5)

    # Model section
    ax_io.plot([0.04, 0.96], [0.445, 0.445], color="#CCCCCC", lw=0.8, ls="--")
    ax_io.text(0.5, 0.44, "Model", ha="center", va="top",
               fontsize=10, color=C_MODEL[1], fontweight="bold")
    _flow_box(ax_io, 0.5, 0.36,
              "WRF-BEP | 3-domain nesting\nd01 (4 km) → d02 (1.33 km) → d03 (0.44 km)",
              "#EEF7EE", C_MODEL[1], bw=0.84, bh=0.08, fontsize=8.0)
    _flow_box(ax_io, 0.5, 0.27,
              "Urban analysis: LA County mask  (14 070 cells)",
              "#EEF7EE", C_MODEL[1], bw=0.84, bh=0.055, fontsize=8.0)

    # Outputs section
    ax_io.plot([0.04, 0.96], [0.22, 0.22], color="#CCCCCC", lw=0.8, ls="--")
    ax_io.text(0.5, 0.215, "Outputs", ha="center", va="top",
               fontsize=10, color=C_OUTPUT[1], fontweight="bold")
    out_items = [
        ("T₂, TSK — air & surface temperature", 0.155),
        ("Turbulent fluxes: HFX, LH, GRDFLX",  0.095),
        ("Radiation: SW, LW, OLR",              0.040),
    ]
    out_items2 = [
        ("PBL height & wind",                   0.155),
        ("Diurnal & spatial analyses",          0.095),
        ("Heat exposure metrics",               0.040),
    ]
    for (txt, y) in out_items:
        _flow_box(ax_io, 0.27, y, txt, "#F5F5F5", C_OUTPUT[1], bw=0.47, bh=0.048, fontsize=7.8)
    for (txt, y) in out_items2:
        _flow_box(ax_io, 0.73, y, txt, "#F5F5F5", C_OUTPUT[1], bw=0.47, bh=0.048, fontsize=7.8)

    # ── Title ────────────────────────────────────────────────────────────────
    fig.suptitle(
        "Study Design: WRF-BEP Urban Attribution + Thermodynamic Global Warming Decomposition",
        fontsize=12.5, fontweight="bold", y=1.005,
    )

    out = OUTDIR / "methods_overview_workflow_v2.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Text note
# ─────────────────────────────────────────────────────────────────────────────

def write_notes():
    note = """\
METHODS OVERVIEW FIGURES — NOTES
Generated: outputs/methods_overview_figures/
==============================================================

FILE: methods_domains_WRF_nesting.png
PURPOSE: Communicate the three-level WRF-BEP nesting hierarchy.
CONTENT:
  - Left panel: full d01 extent (SW CONUS, 4 km, 177×177 grid), with
    d02 (1.33 km) and d03 (0.44 km) nested domains as coloured rectangles.
  - Right panel: zoom to d03 inner domain with urban LA County analysis
    mask (14 070 cells) shaded in amber.
  - Resolution and grid size in legend.
MANUSCRIPT PLACEMENT: Main-text methods (Sect. 2.1 or 2.2, simulation setup).
  A two-panel figure (outer + inner) works well as a half-width column figure.
POLISH NEEDED:
  - Confirm county/state boundary resolution is sufficient for print.
  - If the journal wants the map projection labelled, add a CRS note.

--------------------------------------------------------------

FILE: methods_CONUS_TGW_context.png
PURPOSE: Show where the d01 domain sits in the CONUS context and make
  clear that TGW perturbations enter as ERA5 boundary conditions derived
  from CMIP6 piControl.
CONTENT:
  - Left: CONUS map with d01 (blue rectangle), d03 (green), LA star.
  - Right: schematic TGW forcing chain
    (CMIP6 piControl → Δtas/Δhurs/Δtos → ERA5 BCs → WRF).
MANUSCRIPT PLACEMENT: Methods Sect. 2.6 (TGW forcing), or combined with
  the nesting figure into a two-panel figure for Section 2.
POLISH NEEDED:
  - ERA5+TGW arrows on the map are schematic; adjust placement if needed.
  - The forcing chain box could be turned into a formal Table S1 note in SI.

--------------------------------------------------------------

FILE: methods_overview_workflow_v1.png  (four-column flowchart)
PURPOSE: Full-width overview of inputs → model → experiments → outputs.
  Visually separates urban-factor attribution (amber) from TGW
  thermodynamic attribution (purple).
MANUSCRIPT PLACEMENT: Candidate for a main-text overview figure (e.g.,
  Fig. 1 or Fig. 2 before the detailed methods) or as Supporting Information
  Fig. S1 if the journal discourages flowcharts in the main text.
POLISH NEEDED:
  - Some arrow routing is approximate; fine-tune for camera-ready version.
  - Check font sizes at journal column width (86 mm or 178 mm).

--------------------------------------------------------------

FILE: methods_overview_workflow_v2.png  (two-panel: scenario ladder | I/O)
PURPOSE: Cleaner alternative to v1. Centrepiece is the scenario ladder
  showing the additive urban-factor buildup and TGW decomposition in one
  readable diagram. Right panel lists inputs, model, and outputs compactly.
MANUSCRIPT PLACEMENT: RECOMMENDED as main-text figure.
  Rationale: The scenario ladder is the key conceptual element, and v2
  gives it space to breathe. The I/O panel is a quick reader reference.
  Works well at full journal width (178 mm).
POLISH NEEDED:
  - Scenario descriptions on the ladder could be shortened further if width
    is tight.
  - Consider replacing ERA5 label with "Meteorological reanalysis" if
    ERA5 is not described before this figure appears.

==============================================================
RECOMMENDATION:
  Use methods_overview_workflow_v2.png as the primary workflow figure
  (main text). Place methods_domains_WRF_nesting.png in Sect. 2.1.
  Place methods_CONUS_TGW_context.png in Sect. 2.6 or Supporting Info.
  If one combined methods figure is preferred, merge the nesting zoom
  panel from Fig. 1 with the v2 workflow using matplotlib subfigures.
"""
    p = OUTDIR / "methods_figure_notes.txt"
    p.write_text(note)
    print(f"  Saved → {p.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== Creating methods overview figures ===\n")
    print("Figure 1: WRF-BEP nesting configuration (two panels saved separately) ...")
    make_nesting_figure()

    print("\nFigure 1c: CONUS domain LU_INDEX map ...")
    make_conus_lu_figure()

    print("\nFigure 2: CONUS TGW context ...")
    make_conus_tgw_figure()

    print("\nFigure 3a: Workflow overview v1 (four-column flowchart) ...")
    make_workflow_figure_v1()

    print("\nFigure 3b: Workflow overview v2 (scenario-ladder + I/O panel) ...")
    make_workflow_figure_v2()

    print("\nWriting notes ...")
    write_notes()

    print(f"\nAll figures saved to: {OUTDIR}\n")
    for f in sorted(OUTDIR.iterdir()):
        print(f"  {f.name}")
