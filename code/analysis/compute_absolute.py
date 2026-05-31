"""
analysis/compute_absolute.py — Load and cache absolute values for target scenarios.

Loads all time-varying variables + CLDFRA for three key scenarios:
  7b  : Current urban reality (all urban elements active)
  84  : Counterfactual (no urban elements — built, AH, veg, irrig all removed)
  7c  : Future climate scenario with current urban form

Computes urban spatial statistics (same mask as impact analysis) and
writes three CSV files in the same format as compute_impacts.py output.

Caching
-------
Each scenario's arrays are cached to:
    outputs/cache/abs_{scenario}.npz

CSVs written
------------
    outputs/csv/absolute_daily_stats.csv
    outputs/csv/absolute_hourly_stats.csv   (N_HOURS rows per var/scenario)
    outputs/csv/absolute_diurnal_stats.csv  (24 rows per var/scenario)

CLI
---
    python analysis/compute_absolute.py [--force]
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from utils.wrf_io  import load_all_vars, load_cldfra
from utils.masks   import load_masks, urban_stats

CACHE_DIR = config.OUTDIR / "cache"


# ── Cache I/O ─────────────────────────────────────────────────────────────

def _cache_path(scenario: str) -> Path:
    return CACHE_DIR / f"abs_{scenario}.npz"


def _save_cache(scenario: str, data: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(_cache_path(scenario)), **data)


def _load_cache(scenario: str) -> dict:
    npz = np.load(str(_cache_path(scenario)))
    return {k: npz[k] for k in npz.files}


def cache_exists(scenario: str) -> bool:
    return _cache_path(scenario).exists()


# ── Scenario loading ──────────────────────────────────────────────────────

def _load_scenario_abs(scenario: str) -> dict:
    """Load all vars + CLDFRA for one scenario; returns flat data dict."""
    data = load_all_vars(scenario, include_smois=True)
    try:
        data["CLDFRA"] = load_cldfra(scenario)
    except Exception as e:
        print(f"\n  WARNING: CLDFRA skipped for '{scenario}': {e}")
    return data


# ── CSV builders ──────────────────────────────────────────────────────────

def _meta(var: str) -> dict:
    return config.DESIGN_PARAM_META.get(var) or config.VAR_META.get(var, {})


def _build_daily_csv(all_stats: dict) -> pd.DataFrame:
    rows = []
    for sc, var_stats in all_stats.items():
        label = config.ABS_SCENARIO_LABELS.get(sc, sc)
        for var, st in var_stats.items():
            rows.append({
                "scenario":       sc,
                "scenario_label": label,
                "variable":       var,
                "units":          _meta(var).get("units", "–"),
                "daily_mean":     round(st["daily_mean"], 6),
                "daily_std":      round(st["daily_std"],  6),
                "daily_p10":      round(st["daily_p10"],  6),
                "daily_p25":      round(st["daily_p25"],  6),
                "daily_p50":      round(st["daily_p50"],  6),
                "daily_p75":      round(st["daily_p75"],  6),
                "daily_p90":      round(st["daily_p90"],  6),
            })
    return pd.DataFrame(rows)


def _build_hourly_csv(all_stats: dict) -> pd.DataFrame:
    rows = []
    for sc, var_stats in all_stats.items():
        label = config.ABS_SCENARIO_LABELS.get(sc, sc)
        for var, st in var_stats.items():
            if "hourly_mean" not in st:
                continue
            units = _meta(var).get("units", "–")
            for h in range(config.N_HOURS):
                rows.append({
                    "scenario":       sc,
                    "scenario_label": label,
                    "variable":       var,
                    "units":          units,
                    "hour_index":     h,
                    "hourly_mean":    round(float(st["hourly_mean"][h]), 6),
                    "hourly_std":     round(float(st["hourly_std"][h]),  6),
                })
    return pd.DataFrame(rows)


def _build_diurnal_csv(all_stats: dict) -> pd.DataFrame:
    rows = []
    for sc, var_stats in all_stats.items():
        label = config.ABS_SCENARIO_LABELS.get(sc, sc)
        for var, st in var_stats.items():
            if "diurnal_mean" not in st:
                continue
            units = _meta(var).get("units", "–")
            for h in range(24):
                rows.append({
                    "scenario":       sc,
                    "scenario_label": label,
                    "variable":       var,
                    "units":          units,
                    "hour_pdt":       h,
                    "diurnal_mean":   round(float(st["diurnal_mean"][h]), 6),
                    "diurnal_std":    round(float(st["diurnal_std"][h]),  6),
                })
    return pd.DataFrame(rows)


# ── Main entry point ──────────────────────────────────────────────────────

def load_absolute_scenarios(
    scenarios: list = None,
    force_recompute: bool = False,
) -> tuple:
    """
    Load absolute values for target scenarios, using cache where available.

    Parameters
    ----------
    scenarios       : list of scenario IDs; defaults to config.ABS_SCENARIOS
    force_recompute : ignore cache and re-read wrfout files

    Returns
    -------
    (abs_data, abs_stats)
        abs_data  : scenario → {varname: ndarray}
        abs_stats : scenario → {varname: stats_dict}

    Side effects
    ------------
    Writes:
        outputs/cache/abs_{scenario}.npz      for each scenario
        outputs/csv/absolute_daily_stats.csv
        outputs/csv/absolute_hourly_stats.csv
        outputs/csv/absolute_diurnal_stats.csv
    """
    if scenarios is None:
        scenarios = config.ABS_SCENARIOS

    config.make_output_dirs()
    mask = load_masks()["analysis_mask"]

    print(f"\nAnalysis domain: {mask.sum():,} urban cells within LA County")
    print(f"Processing {len(scenarios)} scenarios (absolute values)...\n")

    abs_data:  dict = {}
    abs_stats: dict = {}

    wall_t0 = time.time()

    for sc in scenarios:
        label = config.ABS_SCENARIO_LABELS.get(sc, sc)
        print(f"{'─'*55}")
        print(f"  Scenario: {label}")

        if cache_exists(sc) and not force_recompute:
            print(f"  [{sc}] Loading from cache: {_cache_path(sc).name}")
            data = _load_cache(sc)
        else:
            print(f"  [{sc}] Loading from wrfout ...", end="", flush=True)
            t0 = time.time()
            data = _load_scenario_abs(sc)
            print(f" {time.time()-t0:.0f}s", flush=True)

            print(f"  [{sc}] Caching to disk ...", end="", flush=True)
            _save_cache(sc, data)
            print(" done", flush=True)

        abs_data[sc] = data

        print(f"  [{sc}] Computing spatial stats ...", end="", flush=True)
        t0 = time.time()
        abs_stats[sc] = {var: urban_stats(arr, mask) for var, arr in data.items()}
        print(f" {time.time()-t0:.1f}s", flush=True)

    print(f"\n{'─'*55}")
    print(f"All scenarios done in {time.time()-wall_t0:.0f}s")

    # ── Write CSVs ──────────────────────────────────────────────
    print("\nWriting CSVs ...", end="", flush=True)
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)

    daily_df   = _build_daily_csv(abs_stats)
    hourly_df  = _build_hourly_csv(abs_stats)
    diurnal_df = _build_diurnal_csv(abs_stats)

    daily_df.to_csv(  config.CSV_DIR / "absolute_daily_stats.csv",   index=False)
    hourly_df.to_csv( config.CSV_DIR / "absolute_hourly_stats.csv",  index=False)
    diurnal_df.to_csv(config.CSV_DIR / "absolute_diurnal_stats.csv", index=False)

    print(f" done")
    print(f"  → absolute_daily_stats.csv   ({len(daily_df)} rows)")
    print(f"  → absolute_hourly_stats.csv  ({len(hourly_df)} rows)")
    print(f"  → absolute_diurnal_stats.csv ({len(diurnal_df)} rows)")

    return abs_data, abs_stats


def load_cached_absolute(scenarios: list = None) -> dict:
    """
    Reload cached absolute arrays without reading wrfout files.

    Returns
    -------
    dict  scenario → {varname: ndarray}

    Raises
    ------
    FileNotFoundError if any scenario cache is missing.
    """
    if scenarios is None:
        scenarios = config.ABS_SCENARIOS
    result = {}
    for sc in scenarios:
        path = _cache_path(sc)
        if not path.exists():
            raise FileNotFoundError(
                f"Absolute cache missing for '{sc}': {path}\n"
                "Run load_absolute_scenarios() first."
            )
        result[sc] = _load_cache(sc)
    return result


# ── General variable patch ─────────────────────────────────────────────────

def patch_abs_cache_with_var(varname: str) -> None:
    """
    Add a single 2D variable to every absolute scenario cache without
    re-loading all variables from wrfout.

    Reads *varname* from the analysis window of each scenario's wrfout file,
    patches the existing abs_{scenario}.npz caches, and rewrites all three
    absolute CSVs to include the new variable.
    """
    from utils.wrf_io import load_var

    mask  = load_masks()["analysis_mask"]
    scenarios = config.ABS_SCENARIOS

    print(f"\nPatching absolute caches with {varname} ...")
    import time as _time

    for sc in scenarios:
        path = _cache_path(sc)
        if not path.exists():
            raise FileNotFoundError(
                f"Absolute cache missing for '{sc}': {path}\n"
                "Run load_absolute_scenarios() first."
            )
        print(f"  {sc:6s} loading {varname} ...", end="", flush=True)
        t0  = _time.time()
        arr = load_var(sc, varname)
        print(f" {_time.time()-t0:.0f}s", flush=True)

        existing = _load_cache(sc)
        existing[varname] = arr.astype(np.float32)
        _save_cache(sc, existing)
        print(f"  {sc:6s} cache patched")

    # Rewrite CSVs by re-computing stats from patched caches
    print("Re-computing stats and rewriting CSVs ...")
    abs_data  = load_cached_absolute(scenarios)
    abs_stats = {sc: {v: urban_stats(a, mask) for v, a in d.items()}
                 for sc, d in abs_data.items()}

    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    _build_daily_csv(abs_stats).to_csv(
        config.CSV_DIR / "absolute_daily_stats.csv", index=False)
    _build_hourly_csv(abs_stats).to_csv(
        config.CSV_DIR / "absolute_hourly_stats.csv", index=False)
    _build_diurnal_csv(abs_stats).to_csv(
        config.CSV_DIR / "absolute_diurnal_stats.csv", index=False)
    print(f"{varname} patch complete for absolute scenarios.")


# ── Design-parameter patch ────────────────────────────────────────────────

def patch_abs_cache_with_design_params() -> None:
    """
    Add the four encoded design input parameters to every absolute scenario cache.

    AHMAX_Wm2, VEG_TYPE, GVF_pct, and IRR_pct are decoded from the LAI
    field in each scenario's wrfinput_d03 via utils.wrf_io.load_design_params().
    The existing abs_{scenario}.npz caches are patched in-place and all three
    absolute CSVs are rewritten to include the new (static) variables.
    """
    from utils.wrf_io import load_design_params
    import time as _time

    mask      = load_masks()["analysis_mask"]
    scenarios = config.ABS_SCENARIOS

    print("\nPatching absolute caches with design params ...")

    for sc in scenarios:
        path = _cache_path(sc)
        if not path.exists():
            raise FileNotFoundError(
                f"Absolute cache missing for '{sc}': {path}\n"
                "Run load_absolute_scenarios() first."
            )
        print(f"  {sc:6s} loading design params ...", end="", flush=True)
        t0     = _time.time()
        params = load_design_params(sc)   # {AHMAX_Wm2, VEG_TYPE, GVF_pct, IRR_pct}
        print(f" {_time.time()-t0:.0f}s", flush=True)

        existing = _load_cache(sc)
        for k, v in params.items():
            existing[k] = v.astype(np.float32)
        _save_cache(sc, existing)
        print(f"  {sc:6s} cache patched  ({list(params.keys())})")

    # Rewrite CSVs by re-computing stats from patched caches
    print("Re-computing stats and rewriting CSVs ...")
    abs_data  = load_cached_absolute(scenarios)
    abs_stats = {sc: {v: urban_stats(a, mask) for v, a in d.items()}
                 for sc, d in abs_data.items()}

    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    _build_daily_csv(abs_stats).to_csv(
        config.CSV_DIR / "absolute_daily_stats.csv", index=False)
    _build_hourly_csv(abs_stats).to_csv(
        config.CSV_DIR / "absolute_hourly_stats.csv", index=False)
    _build_diurnal_csv(abs_stats).to_csv(
        config.CSV_DIR / "absolute_diurnal_stats.csv", index=False)
    print("Design params patch complete for absolute scenarios.")


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Load absolute WRF scenario values and write CSVs."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Ignore cached .npz files and re-read from wrfout."
    )
    parser.add_argument(
        "--patch-var", metavar="VARNAME",
        help="Add one 2D variable to existing abs caches (e.g. --patch-var SWUPT)."
    )
    parser.add_argument(
        "--patch-design-params", action="store_true",
        help="Add AHMAX_Wm2, VEG_TYPE, GVF_pct, IRR_pct to existing abs caches."
    )
    args = parser.parse_args()

    if args.patch_design_params:
        patch_abs_cache_with_design_params()
    elif args.patch_var:
        patch_abs_cache_with_var(args.patch_var)
    else:
        load_absolute_scenarios(force_recompute=args.force)
