"""
utils/wrf_io.py — Efficient I/O for WRF output files.

Key design principle:
    Each wrfout file is ~128–175 GB.  We only need the configured analysis
    window (config.ANALYSIS_START_UTC → config.ANALYSIS_END_UTC).  netCDF4
    supports partial reads via index slicing, so we locate the target time
    indices once per file and read only those slices.

Public API:
    find_analysis_period_indices(path)  → (i_start, i_end)
    load_var(scenario, varname)         → (N_HOURS, ny, nx) float32
    load_smois(scenario, layer)         → (N_HOURS, ny, nx) float32
    load_coords(scenario)               → dict of (ny, nx) arrays
    load_design_params(scenario)        → dict of 4 (ny, nx) float32 arrays
    load_cldfra(scenario)               → (N_HOURS, ny, nx) float32
    load_all_vars(scenario)             → dict varname → (N_HOURS, ny, nx)
"""

import sys
from pathlib import Path
from typing import Optional

import netCDF4 as nc
import numpy as np

# Allow running from any directory by adding the project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


# ── Internal helpers ─────────────────────────────────────────────────────────

def _decode_times(times_var) -> list[str]:
    """
    Decode WRF's Times variable (char array) into a list of strings.
    Handles both byte and str char arrays across netCDF4 versions.
    Returns strings in the format 'YYYY-MM-DD_HH:MM:SS'.
    """
    raw = times_var[:]
    if raw.dtype.kind in ("S", "U", "O"):
        # Already string-like rows
        return ["".join(row.astype(str)).strip() for row in raw]
    else:
        # bytes → decode
        return [b"".join(row).decode("utf-8").strip() for row in raw]


# ── Time index lookup ────────────────────────────────────────────────────────

def find_analysis_period_indices(wrfout_path) -> tuple[int, int]:
    """
    Find start and end (exclusive) time indices for the configured analysis
    period in a wrfout file.

    The period is defined in config.py via:
        ANALYSIS_START_UTC  datetime object
        ANALYSIS_END_UTC    datetime object (inclusive end)
        N_HOURS             expected number of steps

    To change the analysis window, update only config.py.

    Parameters
    ----------
    wrfout_path : str or Path

    Returns
    -------
    (i_start, i_end) — wrfout[i_start:i_end] spans exactly N_HOURS steps.

    Raises
    ------
    ValueError if the period is not found or step count != N_HOURS.
    """
    with nc.Dataset(str(wrfout_path), "r") as ds:
        times = _decode_times(ds.variables["Times"])

    # Format datetime config values to WRF timestamp strings
    target_start = config.ANALYSIS_START_UTC.strftime("%Y-%m-%d_%H:%M:%S")
    target_end   = config.ANALYSIS_END_UTC.strftime("%Y-%m-%d_%H:%M:%S")

    try:
        i_start = times.index(target_start)
        i_end   = times.index(target_end) + 1   # +1 → exclusive slice
    except ValueError as exc:
        available = f"{times[0]}  →  {times[-1]}"
        raise ValueError(
            f"Analysis period not found in {wrfout_path}\n"
            f"  Looking for : {target_start} → {target_end}\n"
            f"  File covers : {available}"
        ) from exc

    n = i_end - i_start
    if n != config.N_HOURS:
        raise ValueError(
            f"Expected {config.N_HOURS} time steps, found {n} "
            f"(indices {i_start}:{i_end}) in {wrfout_path}"
        )
    return i_start, i_end


# Keep old name as alias for any external scripts not yet updated
find_july6_indices = find_analysis_period_indices


# ── Variable loaders ─────────────────────────────────────────────────────────

def load_var(
    scenario: str,
    varname: str,
    t_indices: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """
    Load a single 2D variable for the July 6 PDT analysis window.

    Parameters
    ----------
    scenario  : scenario ID (e.g. "7b", "83")
    varname   : WRF variable name (e.g. "T2", "HFX")
    t_indices : pre-computed (i_start, i_end); found automatically if None

    Returns
    -------
    np.ndarray  shape (24, south_north, west_east), dtype float32
    """
    path = config.wrfout_path(scenario)
    with nc.Dataset(str(path), "r") as ds:
        if varname not in ds.variables:
            raise KeyError(f"'{varname}' not found in scenario '{scenario}' wrfout")
        if t_indices is None:
            t_indices = find_analysis_period_indices(path)
        i0, i1 = t_indices
        data = ds.variables[varname][i0:i1, ...]   # (24, ny, nx)
    return np.array(data, dtype=np.float32)


def load_smois(
    scenario: str,
    layer: int = 0,
    t_indices: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """
    Load soil moisture for one layer for the July 6 PDT window.

    Parameters
    ----------
    scenario : scenario ID
    layer    : soil layer index  0=0–10 cm, 1=10–40 cm, 2=40–100 cm, 3=100–200 cm

    Returns
    -------
    np.ndarray  shape (24, ny, nx), dtype float32
    """
    path = config.wrfout_path(scenario)
    with nc.Dataset(str(path), "r") as ds:
        if t_indices is None:
            t_indices = find_analysis_period_indices(path)
        i0, i1 = t_indices
        data = ds.variables["SMOIS"][i0:i1, layer, :, :]   # (24, ny, nx)
    return np.array(data, dtype=np.float32)


def load_coords(scenario: str) -> dict[str, np.ndarray]:
    """
    Load static coordinate and land-mask fields from wrfout (time index 0).

    Returns
    -------
    dict with keys XLAT, XLONG, LANDMASK, LU_INDEX  — each shape (ny, nx).
    """
    path = config.wrfout_path(scenario)
    coords: dict[str, np.ndarray] = {}
    with nc.Dataset(str(path), "r") as ds:
        for var in config.COORD_VARS:
            if var in ds.variables:
                coords[var] = np.array(ds.variables[var][0], dtype=np.float32)
    return coords


def _decode_lai_encoded(lai_raw: np.ndarray) -> dict[str, np.ndarray]:
    """
    Decode the custom-encoded LAI field into 4 urban design parameters.

    In these WRF runs LAI is repurposed to pack four parameters as an
    8-digit integer:
        LAI_encoded = [AH/10][VEGTYPE][GVF%][IRR%]

    Each field occupies 2 decimal digits (base-100 packing):
        AH2  = (lai_int // 10**6) % 100  →  AHMAX_Wm2 = AH2 * 10.0  [W m⁻²]
        VT2  = (lai_int // 10**4) % 100  →  VEG_TYPE_CODE             [–]
        GVF2 = (lai_int // 10**2) % 100  →  GVF_pct                   [%]
        IRR2 = (lai_int // 10**0) % 100  →  IRR_pct                   [%]

    Parameters
    ----------
    lai_raw : (ny, nx) float array of raw encoded LAI values

    Returns
    -------
    dict with keys AHMAX_Wm2, VEG_TYPE, GVF_pct, IRR_pct — each (ny, nx) float32
    """
    lai_int = np.round(lai_raw).astype(np.int64)

    ah2  = (lai_int // 10**6) % 100
    vt2  = (lai_int // 10**4) % 100
    gvf2 = (lai_int // 10**2) % 100
    irr2 = (lai_int // 10**0) % 100

    return {
        "AHMAX_Wm2": (ah2  * 10.0).astype(np.float32),   # W m⁻²
        "VEG_TYPE":  vt2.astype(np.float32),               # code
        "GVF_pct":   gvf2.astype(np.float32),              # %
        "IRR_pct":   irr2.astype(np.float32),              # %
    }


def load_design_params(scenario: str) -> dict[str, np.ndarray]:
    """
    Load and decode the four urban design parameters from wrfinput_d03.

    The LAI field in wrfinput stores an 8-digit encoded integer (see
    _decode_lai_encoded for the full scheme).  We read LAI from wrfinput
    at time index 0 (static initial condition) and return the four
    decoded spatial fields.

    Parameters
    ----------
    scenario : scenario ID (e.g. "7b", "83")

    Returns
    -------
    dict with keys:
        "AHMAX_Wm2"  — max anthropogenic heat flux       (ny, nx) float32  [W m⁻²]
        "VEG_TYPE"   — vegetation type code              (ny, nx) float32  [–]
        "GVF_pct"    — green vegetation fraction         (ny, nx) float32  [%]
        "IRR_pct"    — irrigation fraction               (ny, nx) float32  [%]
    """
    winput = config.wrfinput_path(scenario)
    with nc.Dataset(str(winput), "r") as ds:
        if "LAI" in ds.variables:
            lai_raw = np.array(ds.variables["LAI"][0, :, :], dtype=np.float64)
        else:
            raise KeyError(
                f"'LAI' not found in wrfinput_d03 for scenario '{scenario}'"
            )
    return _decode_lai_encoded(lai_raw)


def load_all_vars(
    scenario: str,
    varnames: Optional[list[str]] = None,
    include_smois: bool = True,
) -> dict[str, np.ndarray]:
    """
    Load all analysis variables for one scenario in a single file open.
    More efficient than repeated load_var() calls (one open/seek per file).

    Parameters
    ----------
    scenario      : scenario ID
    varnames      : 2D variable names to load; defaults to config.ALL_VARS_2D
    include_smois : if True, also load all 4 soil-moisture layers as
                    "SMOIS_L0" … "SMOIS_L3"

    Returns
    -------
    dict  varname → np.ndarray (24, ny, nx) float32
          "SMOIS_L{n}" keys for soil-moisture layers when include_smois=True
    """
    if varnames is None:
        varnames = config.ALL_VARS_2D

    path   = config.wrfout_path(scenario)
    result: dict[str, np.ndarray] = {}

    with nc.Dataset(str(path), "r") as ds:
        i0, i1 = find_analysis_period_indices(path)

        for var in varnames:
            if var in ds.variables:
                result[var] = np.array(
                    ds.variables[var][i0:i1, ...], dtype=np.float32
                )
            else:
                print(f"  [wrf_io] WARNING: '{var}' not in scenario '{scenario}'")

        if include_smois and "SMOIS" in ds.variables:
            for layer in range(4):
                key = f"SMOIS_L{layer}"
                result[key] = np.array(
                    ds.variables["SMOIS"][i0:i1, layer, :, :], dtype=np.float32
                )

    # WSPD is not a WRF output variable — derive from U10 and V10.
    if "U10" in result and "V10" in result:
        result["WSPD"] = np.sqrt(result["U10"] ** 2 + result["V10"] ** 2)

    return result


def load_cldfra(
    scenario: str,
    t_indices: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """
    Load CLDFRA and reduce to low-level cloud fraction (~0–2 km AGL).

    CLDFRA in wrfout is 4-D: (Time, bottom_top, south_north, west_east).
    Low-level clouds (bottom 5 model levels) have a 3–4× stronger surface
    radiative effect than high clouds, making them most relevant for UHI
    and surface temperature analysis.

    Reduction: mean across the bottom 5 model levels (levels 0–4 inclusive).

    Parameters
    ----------
    scenario  : scenario ID
    t_indices : (i_start, i_end); found automatically if None

    Returns
    -------
    np.ndarray  shape (N_HOURS, ny, nx), dtype float32
        Low-level cloud fraction for each hour of the analysis window.
    """
    path = config.wrfout_path(scenario)
    with nc.Dataset(str(path), "r") as ds:
        if "CLDFRA" not in ds.variables:
            raise KeyError(f"'CLDFRA' not found in scenario '{scenario}' wrfout")
        if t_indices is None:
            t_indices = find_analysis_period_indices(path)
        i0, i1 = t_indices
        # Read only bottom 5 levels: (N_HOURS, 5, ny, nx) → mean → (N_HOURS, ny, nx)
        cldfra_low = ds.variables["CLDFRA"][i0:i1, 0:5, :, :]
        cldfra_2d  = np.mean(cldfra_low, axis=1)
    return np.array(cldfra_2d, dtype=np.float32)
