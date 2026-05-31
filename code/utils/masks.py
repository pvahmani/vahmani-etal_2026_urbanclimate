"""
utils/masks.py — Spatial masks for the LA urban heat analysis domain.

Analysis domain
---------------
    analysis_mask = metro_mask & la_mask
    Urban cells that fall within Los Angeles County boundaries.

Boundary overlays for spatial maps
------------------------------------
    black  : metro_boundary                  full urban-metro perimeter
    yellow : metro_boundary & la_mask        metro perimeter inside LA County

Public API
----------
    load_masks()                → dict of all (ny, nx) bool arrays
    get_analysis_mask()         → (ny, nx) bool  [shortcut]
    apply_mask(data, mask)      → same shape as data, NaN outside mask
    urban_mean(data, mask)      → spatial mean over analysis domain
    urban_std(data, mask)       → spatial std  over analysis domain
    urban_stats(data, mask)     → dict: mean, std, p10, p25, p50, p75, p90
"""

import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

import netCDF4 as nc
import numpy as np
from scipy.ndimage import label as _sc_label, binary_erosion as _binary_erosion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


# ── Mask loading ─────────────────────────────────────────────────────────────

def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Return only the largest connected component of a boolean mask."""
    labeled, n = _sc_label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0   # ignore background
    return labeled == int(sizes.argmax())


@lru_cache(maxsize=1)
def load_masks() -> dict[str, np.ndarray]:
    """
    Load, combine, and cache all spatial mask arrays.

    Returns
    -------
    dict with keys:
        la_mask               (ny, nx) bool  — LA County cells
        metro_mask            (ny, nx) bool  — urban metro cells
        metro_boundary        (ny, nx) bool  — urban metro outer boundary
        analysis_mask         (ny, nx) bool  — urban cells inside LA County
        boundary_black        (ny, nx) bool  — metro_boundary (all)
        boundary_yellow       (ny, nx) bool  — metro_boundary ∩ la_mask
    """
    with nc.Dataset(str(config.LA_COUNTY_MASK_FILE), "r") as ds:
        la_mask  = np.array(ds.variables["la_mask"][:],  dtype=bool)

    with nc.Dataset(str(config.URBAN_METRO_MASK_FILE), "r") as ds:
        metro_mask     = np.array(ds.variables["metro_mask"][:],     dtype=bool)
        metro_boundary = np.array(ds.variables["metro_boundary"][:], dtype=bool)

    analysis_mask = metro_mask & la_mask
    analysis_mask = _largest_component(analysis_mask)
    # LA county inner boundary (perimeter pixels of la_mask)
    la_boundary = la_mask & ~_binary_erosion(la_mask, border_value=0)
    # LA county boundary pixels that fall within the urban metro area
    la_urban_boundary = la_boundary & metro_mask

    return {
        "la_mask":        la_mask,
        "metro_mask":     metro_mask,
        "metro_boundary": metro_boundary,
        "analysis_mask":  analysis_mask,
        # Boundary overlays — black covers the full metro perimeter;
        # yellow marks the portion of that perimeter inside LA County.
        "boundary_black":  metro_boundary,
        "boundary_yellow": metro_boundary & la_mask,
        "la_urban_boundary": la_urban_boundary,
    }


def get_analysis_mask() -> np.ndarray:
    """Return the (ny, nx) bool analysis mask (urban cells inside LA County)."""
    return load_masks()["analysis_mask"]


# ── Mask application ─────────────────────────────────────────────────────────

def apply_mask(
    data: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Set cells outside the mask to NaN.

    Parameters
    ----------
    data : (..., ny, nx) float array
    mask : (ny, nx) bool — True = keep; defaults to analysis_mask

    Returns
    -------
    np.ndarray same shape as data, float32, with out-of-mask cells = NaN
    """
    if mask is None:
        mask = get_analysis_mask()

    out = np.array(data, dtype=np.float32)
    # Broadcast mask across any leading dimensions (e.g. time axis)
    out[..., ~mask] = np.nan
    return out


# ── Spatial statistics over the analysis domain ───────────────────────────────

def _select_urban_cells(
    data: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extract only the urban LA County cells from data.

    Parameters
    ----------
    data : (ny, nx) or (time, ny, nx) float array
    mask : (ny, nx) bool; defaults to analysis_mask

    Returns
    -------
    (N,) or (time, N) float array — N = number of True cells in mask
    """
    if mask is None:
        mask = get_analysis_mask()

    if data.ndim == 2:
        return data[mask]                     # (N,)
    elif data.ndim == 3:
        return data[:, mask]                  # (time, N)
    else:
        raise ValueError(f"Expected 2D or 3D data, got shape {data.shape}")


def urban_mean(
    data: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Spatial mean over urban LA County cells.

    Parameters
    ----------
    data : (ny, nx) or (time, ny, nx)

    Returns
    -------
    scalar or (time,) array
    """
    cells = _select_urban_cells(data, mask)
    return np.nanmean(cells, axis=-1)


def urban_std(
    data: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Spatial std over urban LA County cells.

    Parameters
    ----------
    data : (ny, nx) or (time, ny, nx)

    Returns
    -------
    scalar or (time,) array
    """
    cells = _select_urban_cells(data, mask)
    return np.nanstd(cells, axis=-1)


def urban_stats(
    data: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> dict:
    """
    Full spatial statistics over urban LA County cells.

    Collapses both time and space:  stats are scalars summarising the
    full (time × urban-cells) distribution of the input array.

    Parameters
    ----------
    data : (ny, nx) or (time, ny, nx)

    Returns
    -------
    dict:
        daily_mean  — mean over time AND space
        daily_std   — std  over space (averaged over time)
        daily_p10, daily_p25, daily_p50, daily_p75, daily_p90
        hourly_mean — (time,) spatial mean at each hour       [time-varying only]
        hourly_std  — (time,) spatial std  at each hour       [time-varying only]
    """
    cells = _select_urban_cells(data, mask)   # (N,) or (time, N)

    result: dict = {}

    if cells.ndim == 1:
        # Static (ny, nx) field
        flat = cells
        result["daily_mean"] = float(np.nanmean(flat))
        result["daily_std"]  = float(np.nanstd(flat))
        for p in (10, 25, 50, 75, 90):
            result[f"daily_p{p}"] = float(np.nanpercentile(flat, p))

    else:
        # Time-varying (T, N) field  — T = N_HOURS (24 for single day, 240 for 10-day, etc.)
        T, N = cells.shape
        flat = cells.ravel()

        result["daily_mean"] = float(np.nanmean(flat))
        result["daily_std"]  = float(np.nanstd(cells, axis=-1).mean())  # mean of hourly stds
        for p in (10, 25, 50, 75, 90):
            result[f"daily_p{p}"] = float(np.nanpercentile(flat, p))

        result["hourly_mean"] = np.nanmean(cells, axis=-1)   # (T,) full time series
        result["hourly_std"]  = np.nanstd(cells,  axis=-1)   # (T,)

        # Diurnal mean cycle: reshape (T, N) → (n_days, 24, N), average over days.
        # NOTE (multi-day extension): this block is where multi-day averaging happens.
        # For a single day (T=24), n_days=1 and diurnal == hourly unchanged.
        # For N_DAYS days (T=N_DAYS*24), produces a 24-h mean cycle averaged over all days.
        if T % 24 == 0:
            n_days  = T // 24
            cells3d = cells.reshape(n_days, 24, N)                      # (n_days, 24, N)
            result["diurnal_mean"] = np.nanmean(cells3d, axis=(0, -1))  # (24,) — avg over days and space
            # diurnal_std: spatial std at each PDT hour, averaged across days
            result["diurnal_std"]  = np.nanmean(np.nanstd(cells3d, axis=-1), axis=0)  # (24,)
        else:
            # T not divisible by 24 — fall back to first 24 hours
            result["diurnal_mean"] = result["hourly_mean"][:24]
            result["diurnal_std"]  = result["hourly_std"][:24]

    return result
