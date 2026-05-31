"""
config.py — Central configuration for the LA Urban Heat WRF Analysis.

All paths, scenario definitions, variable metadata, and constants live here.
Import this module from any analysis or plotting script.

Environment:
    /global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
    (load with: module load python/3.10 && conda activate $HOME/conda_envs/wrfenv)
"""

from pathlib import Path

# ============================================================
# Paths
# ============================================================

MAINDIR = Path("/global/cfs/projectdirs/m2702/Pouya/PROJECT_2021_IM3_Phase_2/STUDY_2024_Urban_Heat_LA")
WORKDIR = MAINDIR / "00.claude_code"

PYTHON  = "/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python"


def wrfout_path(scenario: str) -> Path:
    """Full path to a scenario's d03 WRF output file."""
    return MAINDIR / scenario / "wrfout_d03_2018-06-30_00:00:00"


def wrfinput_path(scenario: str) -> Path:
    """Full path to a scenario's d03 WRF input file (static fields)."""
    return MAINDIR / scenario / "wrfinput_d03"


# ============================================================
# Scenarios
# ============================================================

SCENARIOS = ["7c", "7c1", "83", "84", "82b", "81b", "7b"]

# Comparison pairs: (sc2, sc1, long_label, short_label)
# Impact is defined as sc2 - sc1
SCENARIO_PAIRS = [
    ("7c",  "7c1", "Thermodynamic effect", "climate"),
    ("83",  "84",  "Built Surfaces",    "built"),
    ("82b", "83",  "Anthropogenic Heat","AH"),
    ("81b", "82b", "Vegetation",        "veg"),
    ("7b",  "81b", "Irrigation",        "irrig"),
    ("7b",  "84",  "Total Urbanization","total_urb"),
]

# Ordered labels for consistent plot ordering
PAIR_LABELS  = [p[2] for p in SCENARIO_PAIRS]   # long names
PAIR_SHORTS  = [p[3] for p in SCENARIO_PAIRS]   # short keys


# ============================================================
# Analysis period — July 1–10, 2018 PDT (10 days, 240 hourly steps)
#
#   PDT = UTC − 7 h
#   July  1 00:00 PDT  →  July  1 07:00 UTC  (ANALYSIS_START_UTC)
#   July 10 23:00 PDT  →  July 11 06:00 UTC  (ANALYSIS_END_UTC, inclusive)
#   → 240 hourly time steps
#
#   To change the period: update the two datetime objects and N_HOURS.
#   Everything downstream (wrf_io, compute_impacts, plots) uses these values.
# ============================================================

from datetime import datetime as _dt

UTC_OFFSET_PDT     = -7                          # PDT is UTC-7
ANALYSIS_START_UTC = _dt(2018,  7,  1,  7, 0)   # July  1 00:00 PDT
ANALYSIS_END_UTC   = _dt(2018,  7, 11,  6, 0)   # July 10 23:00 PDT (inclusive)
N_HOURS            = 240                          # 10 days × 24 h

N_DAYS             = N_HOURS // 24               # 10 — used for diurnal averaging

# 24-hour PDT labels for diurnal (mean cycle) x-axes
PDT_HOUR_LABELS = [f"{h:02d}:00" for h in range(24)]


# ============================================================
# Variables
# ============================================================

# 2D (time, ny, nx) variables to extract from wrfout
VARS_2D = {
    "temperature":  ["T2", "TSK"],
    "heat_fluxes":  ["HFX", "LH", "GRDFLX"],
    # SWUPT: reflected SW at TOA — the SW analog of OLR.
    # SWDNT (incoming solar at TOA) is identical across scenarios (fixed by
    # date/time) so ΔSWDNT ≈ 0 everywhere and is not included.
    # GLW and LWDNB are both downwelling LW at the surface; GLW is what
    # WRF passes into the land-surface scheme, LWDNB is the RRTMG diagnostic.
    "radiation":    ["SWDNB", "SWUPB", "SWUPT", "LWDNB", "LWUPB", "GLW", "OLR"],
    "wind":         ["U10", "V10", "PBLH"],
    # NOTE: WSPD is not a WRF output variable; it is computed from U10 and V10
    # as sqrt(U10**2 + V10**2) inside utils.wrf_io.load_all_vars().
    "land_surface": ["VEGFRA", "ALBEDO", "EMISS"],
    # NOTE: "LAI" in wrfout/wrfinput is NOT leaf area index — it encodes 4
    # urban design parameters as an 8-digit integer.  Use
    # utils.wrf_io.load_design_params() to decode it.
}

# Flat list of all 2D vars (SMOIS handled separately — has a soil-layer dim)
ALL_VARS_2D = [v for group in VARS_2D.values() for v in group]

# Static / coordinate fields (read at time index 0)
COORD_VARS = ["XLAT", "XLONG", "LANDMASK", "LU_INDEX"]

# Soil moisture layers (WRF default Noah LSM depths)
SOIL_LAYERS = {
    0: "0–10 cm",
    1: "10–40 cm",
    2: "40–100 cm",
    3: "100–200 cm",
}

# Variable metadata: display label and physical units
VAR_META = {
    "T2":     {"label": "Near-Surface Air Temperature",   "units": "°C"},
    "TSK":    {"label": "Land Surface Temperature",     "units": "°C"},
    "HFX":    {"label": "Sensible Heat Flux",      "units": "W m⁻²"},
    "LH":     {"label": "Latent Heat Flux",        "units": "W m⁻²"},
    "GRDFLX": {"label": "Ground Heat Flux",        "units": "W m⁻²"},
    "SWDNB":  {"label": "SW Down (sfc)",           "units": "W m⁻²"},
    "SWUPB":  {"label": "SW Up (sfc)",             "units": "W m⁻²"},
    # SWUPT: reflected (upwelling) SW at TOA — SW analog of OLR.
    # SWDNT (downwelling SW at TOA = solar constant × cos SZA) is identical
    # across all scenarios, so it is excluded.
    "SWUPT":  {"label": "SW Up (TOA)",             "units": "W m⁻²"},
    "LWDNB":  {"label": "LW Down (sfc)",           "units": "W m⁻²"},
    "LWUPB":  {"label": "LW Up (sfc)",             "units": "W m⁻²"},
    # GLW: "Downward Long Wave Flux at Ground Surface" — the actual LW input
    # to WRF's land-surface scheme.  Numerically near-identical to LWDNB
    # (RRTMG diagnostic), but is the operative variable in the surface energy
    # balance.  The label distinguishes it from LWDNB.
    "GLW":    {"label": "LW Down (sfc) [LSM]",     "units": "W m⁻²"},
    "OLR":    {"label": "Outgoing LW (TOA)",       "units": "W m⁻²"},
    "U10":    {"label": "10m U-wind",              "units": "m s⁻¹"},
    "V10":    {"label": "10m V-wind",              "units": "m s⁻¹"},
    "WSPD":   {"label": "10m Wind Speed",          "units": "m s⁻¹"},
    "PBLH":   {"label": "PBL Height",              "units": "m"},
    "VEGFRA": {"label": "Vegetation Fraction",     "units": "%"},
    "ALBEDO": {"label": "Albedo",                  "units": "–"},
    "EMISS":  {"label": "Emissivity",              "units": "–"},
    "SMOIS":  {"label": "Soil Moisture",           "units": "m³ m⁻³"},
}

# ============================================================
# Encoded LAI design parameters
#
# In these custom WRF runs, the LAI field stores four urban design
# parameters packed as an 8-digit integer:
#   LAI_encoded = [AH/10][VEGTYPE][GVF%][IRR%]
#
# Decoding (lai_int = round(LAI)):
#   AH2  = (lai_int // 10**6) % 100  →  AHMAX_Wm2  = AH2  * 10.0   [W m⁻²]
#   VT2  = (lai_int // 10**4) % 100  →  VEG_TYPE_CODE               [–]
#   GVF2 = (lai_int // 10**2) % 100  →  GVF_pct                     [%]
#   IRR2 = (lai_int // 10**0) % 100  →  IRR_FRAC_pct                [%]
#
# Use utils.wrf_io.load_design_params(scenario) to get all four arrays.
# ============================================================

DESIGN_PARAM_KEYS = ["AHMAX_Wm2", "VEG_TYPE", "GVF_pct", "IRR_pct"]

DESIGN_PARAM_META = {
    "AHMAX_Wm2": {"label": "Max Anthropogenic Heat", "units": "W m⁻²"},
    "VEG_TYPE":  {"label": "Vegetation Type Code",   "units": "–"},
    "GVF_pct":   {"label": "Green Vegetation Frac",  "units": "%"},
    "IRR_pct":   {"label": "Irrigation Fraction",    "units": "%"},
}


# ============================================================
# Spatial masks
# ============================================================

LA_COUNTY_MASK_FILE   = WORKDIR / "la_county_mask.nc"
URBAN_METRO_MASK_FILE = WORKDIR / "urban_metro_mask.nc"

# Combined analysis domain: urban cells inside LA County
# analysis_mask = metro_mask & la_mask  (built in utils/masks.py)

# Boundary overlay colours for spatial maps
BOUNDARY_COLOR_METRO = "black"   # metro_boundary
BOUNDARY_COLOR_LA    = "yellow"  # metro_boundary ∩ la_mask


# ============================================================
# Output directories
# ============================================================

OUTDIR  = WORKDIR / "outputs"
CSV_DIR = OUTDIR  / "csv"

# Base figures dir — timestamped session folders live inside OUTDIR
FIG_DIR = OUTDIR / "figures"   # kept for backwards compat; prefer get_session_figdir()

_session_figdir = None   # set once per Python session (see get_session_figdir)


def get_session_figdir() -> "Path":
    """
    Return (and lazily create) a timestamped figures folder for this run.

    All plot modules call this so every run's output lands in its own folder:
        outputs/figures_YYYYMMDD_HHMM/
            bar_plots/          spatial_maps/
            time_series/        diurnal/
            bar_absolute/       spatial_absolute/
            diurnal_absolute/
    To pin an existing session folder instead of creating a new one, call
    config.set_session_figdir(path) before the first plot call.
    """
    from datetime import datetime
    global _session_figdir
    if _session_figdir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        _session_figdir = OUTDIR / f"figures_{ts}"
    for sub in (
        "bar_plots", "spatial_maps", "spatial_maps_LAurban", "spatial_maps_full",
        "time_series", "diurnal",
        "bar_absolute", "spatial_absolute", "spatial_absolute_LAurban",
        "spatial_absolute_full", "diurnal_absolute", "time_series_absolute",
    ):
        (_session_figdir / sub).mkdir(parents=True, exist_ok=True)
    return _session_figdir


def set_session_figdir(path: "Path | str") -> None:
    """
    Force all plot modules in this Python session to write into *path*.

    Call this before the first get_session_figdir() invocation, e.g. to
    append new plots to an existing timestamped folder:
        config.set_session_figdir(config.OUTDIR / "figures_20260217_1811")
    """
    global _session_figdir
    _session_figdir = Path(path)


def make_output_dirs() -> None:
    """Create the full output directory tree (idempotent)."""
    get_session_figdir()
    CSV_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Plot defaults
# ============================================================

FIGURE_DPI = 300   # publication quality

CMAP_DIFF  = "RdBu_r"   # all impact difference maps

# ── Factor colours (time-series lines and future bar shading) ──
FACTOR_COLORS = {
    "climate":   "#7F8C8D",   # medium gray — neutral climate signal
    "total_urb": "#2C3E50",   # dark navy — combined urban effect
    "built":     "#C0392B",   # flat red — built surfaces
    "AH":        "#E67E22",   # flat orange — anthropogenic heat
    "veg":       "#16A085",   # teal — vegetation (cooling)
    "irrig":     "#2980B9",   # blue — irrigation
}

# Elements first (top 4), then separator, then aggregates (bottom 2)
BAR_FACTOR_ORDER = ["built", "AH", "veg", "irrig", "total_urb", "climate"]
# Index of the first bar AFTER the separator (0-based, with invert_yaxis)
BAR_SEPARATOR_AFTER = 3   # draw dashed line between irrig (idx 3) and total_urb (idx 4)

# Temperature variables are stored in Kelvin; convert to Celsius for display
KELVIN_VARS       = {"T2", "TSK"}
KELVIN_TO_CELSIUS = -273.15   # offset added to convert K → °C

# ── Variable groups for plotting ───────────────────────────────
# WSPD is computed (not loaded from file) but included in wind group.
# SMOIS_L0–L3 are separate soil layers included as their own group.
PLOT_VAR_GROUPS = {
    "temperature":   ["T2", "TSK"],
    "heat_fluxes":   ["HFX", "LH", "GRDFLX"],
    "radiation":     ["SWDNB", "SWUPB", "SWUPT", "LWDNB", "LWUPB", "GLW", "OLR"],
    "wind":          ["WSPD", "PBLH", "U10", "V10"],
    "land_surface":  ["VEGFRA", "ALBEDO", "EMISS"],
    "soil":          ["SMOIS_L0", "SMOIS_L1", "SMOIS_L2", "SMOIS_L3"],
    # CLDFRA is 4D (time, bottom_top, ny, nx); mean of bottom 5 levels in wrf_io.py
    "cloud":         ["CLDFRA"],
    # Design inputs encoded in the LAI field (static 2D arrays from wrfinput_d03)
    "design_inputs": ["AHMAX_Wm2", "VEG_TYPE", "GVF_pct", "IRR_pct"],
}

# Extended VAR_META entries for computed/derived vars
VAR_META.update({
    "WSPD":     {"label": "10m Wind Speed",         "units": "m s⁻¹"},
    "SMOIS_L0": {"label": "Soil Moist 0–10 cm",    "units": "m³ m⁻³"},
    "SMOIS_L1": {"label": "Soil Moist 10–40 cm",   "units": "m³ m⁻³"},
    "SMOIS_L2": {"label": "Soil Moist 40–100 cm",  "units": "m³ m⁻³"},
    "SMOIS_L3": {"label": "Soil Moist 100–200 cm", "units": "m³ m⁻³"},
    # Low-level cloud fraction: mean of bottom 5 model levels (~0-2 km AGL)
    # Low-level clouds have 3-4× stronger surface radiative effect than high clouds.
    "CLDFRA":   {"label": "Low-Level Cloud Fraction (~0–2 km)", "units": "–"},
})


# ============================================================
# Absolute-value scenario plots
# ============================================================

# Three scenarios to show as absolute-value maps / diurnal / bar plots.
ABS_SCENARIOS = ["7b", "84", "7c1", "7c"]

ABS_SCENARIO_LABELS = {
    "7b":  "Current Urban (7b)",
    "84":  "No Urban (84)",
    "7c1": "Current Climate (7c1)",
    "7c":  "Future Climate (7c)",
}

ABS_SCENARIO_COLORS = {
    "7b":  "#D62728",   # red    — current urban reality
    "84":  "#2CA02C",   # green  — counterfactual (no urban elements)
    "7c1": "#1F77B4",   # blue   — current climate reference (7c pair)
    "7c":  "#9467BD",   # purple — future climate with current urban form
}

# Sequential/diverging colormaps for absolute-value spatial maps.
# Variables that can be negative or bi-directional use diverging colormaps.
ABS_VAR_CMAPS = {
    "T2":       "RdYlBu_r",   # temperature: cool→warm
    "TSK":      "RdYlBu_r",
    "HFX":      "YlOrRd",     # sensible heat: positive-dominant in daytime mean
    "LH":       "YlGnBu",     # latent heat: positive
    "GRDFLX":   "RdBu_r",     # ground flux: mixed sign (day+/night−)
    "SWDNB":    "YlOrRd",
    "SWUPB":    "YlOrRd",
    "SWUPT":    "YlOrRd",   # reflected SW at TOA
    "LWDNB":    "YlOrRd",
    "LWUPB":    "YlOrRd",
    "GLW":      "YlOrRd",
    "OLR":      "YlOrRd",
    "WSPD":     "viridis",
    "U10":      "RdBu_r",     # zonal wind: mixed sign
    "V10":      "RdBu_r",     # meridional wind: mixed sign
    "PBLH":     "plasma",
    "VEGFRA":   "YlGn",
    "ALBEDO":   "viridis",
    "EMISS":    "plasma",
    "SMOIS_L0": "Blues",
    "SMOIS_L1": "Blues",
    "SMOIS_L2": "Blues",
    "SMOIS_L3": "Blues",
    "CLDFRA":    "Blues",
    # Design input parameters (static fields from wrfinput_d03)
    "AHMAX_Wm2": "YlOrRd",   # Anthropogenic heat max: 0–120 W m⁻²
    "VEG_TYPE":  "tab10",    # Vegetation type code: discrete integer categories
    "GVF_pct":   "YlGn",     # Green vegetation fraction: 0–100 %
    "IRR_pct":   "Blues",    # Irrigation fraction: 0–100 %
}
ABS_DEFAULT_CMAP = "viridis"   # fallback for any variable not in ABS_VAR_CMAPS
