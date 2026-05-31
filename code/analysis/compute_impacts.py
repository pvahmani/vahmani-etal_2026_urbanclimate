"""
analysis/compute_impacts.py — Compute sc2 - sc1 impact differences.

For each of the 6 scenario pairs, this module:
  1. Loads all variables for sc2 and sc1 (one file open per scenario).
  2. Computes element-wise differences: impact = sc2 - sc1.
  3. Applies the urban LA County analysis mask.
  4. Computes spatial statistics (mean, std, percentiles, hourly profiles).
  5. Caches diff arrays to outputs/cache/ as .npz files.
  6. Saves summary statistics to outputs/csv/.

Memory strategy
---------------
  Each scenario's full variable set is ~280 MB in RAM.  Pairs are processed
  one at a time (sc2 + sc1 loaded simultaneously → ~560 MB peak per pair),
  then freed before the next pair.

Public API
----------
  compute_all_impacts(force_recompute)
      Main entry point.  Returns (impacts_dict, stats_dict) and writes
      cache + CSV files.

  load_cached_impacts()
      Re-loads previously cached diff arrays without re-reading wrfout.

Output files
------------
  outputs/cache/{pair_short}_diffs.npz   — all diff arrays for one pair
  outputs/csv/impact_daily_stats.csv     — daily mean ± std + percentiles
  outputs/csv/impact_hourly_stats.csv    — hourly spatial mean + std (24 rows/var/pair)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from utils.wrf_io      import load_all_vars, load_design_params, find_analysis_period_indices, load_cldfra
from utils.masks       import load_masks, urban_stats

CACHE_DIR = config.OUTDIR / "cache"


# ── Internal helpers ─────────────────────────────────────────────────────────

def _load_scenario(scenario: str) -> tuple[dict, dict]:
    """
    Load all time-varying vars + design params for one scenario.

    Returns
    -------
    (data_dict, design_dict)
        data_dict   : varname → (24, ny, nx) or (ny, nx) float32
        design_dict : AHMAX_Wm2 / VEG_TYPE / GVF_pct / IRR_pct → (ny, nx)
    """
    data   = load_all_vars(scenario, include_smois=True)
    design = load_design_params(scenario)
    # CLDFRA is 4D in wrfout and requires special handling — load separately.
    # load_cldfra() reads only the bottom 5 levels and returns (N_HOURS, ny, nx).
    try:
        data["CLDFRA"] = load_cldfra(scenario)
    except KeyError as e:
        print(f"  [compute_impacts] WARNING: {e} — CLDFRA skipped for '{scenario}'")
    return data, design


def _diff_dicts(
    d2: dict[str, np.ndarray],
    d1: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Compute d2[var] - d1[var] for all keys present in both dicts.
    Shape is preserved (time-varying or static).
    """
    diffs = {}
    for key in d2:
        if key in d1:
            diffs[key] = d2[key].astype(np.float32) - d1[key].astype(np.float32)
        else:
            print(f"  [compute_impacts] WARNING: '{key}' missing in one scenario — skipping")
    return diffs


def _compute_stats(
    diffs: dict[str, np.ndarray],
    mask: np.ndarray,
) -> dict[str, dict]:
    """
    Compute urban spatial statistics for every diff array.

    Parameters
    ----------
    diffs : varname → (24, ny, nx) or (ny, nx) float array
    mask  : (ny, nx) bool — urban LA County analysis mask

    Returns
    -------
    dict  varname → stats_dict  (see utils.masks.urban_stats for keys)
    """
    stats = {}
    for var, arr in diffs.items():
        stats[var] = urban_stats(arr, mask)
    return stats


# ── Cache I/O ────────────────────────────────────────────────────────────────

def _cache_path(short: str) -> Path:
    return CACHE_DIR / f"{short}_diffs.npz"


def _save_cache(short: str, diffs: dict[str, np.ndarray]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(_cache_path(short)), **diffs)


def _load_cache(short: str) -> dict[str, np.ndarray]:
    npz = np.load(str(_cache_path(short)))
    return {k: npz[k] for k in npz.files}


def cache_exists(short: str) -> bool:
    return _cache_path(short).exists()


# ── CSV output ────────────────────────────────────────────────────────────────

def _build_daily_csv(all_stats: dict) -> pd.DataFrame:
    """
    Build a tidy daily-stats DataFrame.

    Columns: pair, pair_label, variable, units,
             daily_mean, daily_std, daily_p10, daily_p25,
             daily_p50, daily_p75, daily_p90
    """
    rows = []
    for (sc2, sc1, label, short), var_stats in all_stats.items():
        for var, st in var_stats.items():
            meta  = config.DESIGN_PARAM_META.get(var) or config.VAR_META.get(var, {})
            units = meta.get("units", "–")
            rows.append({
                "pair":       short,
                "pair_label": label,
                "sc2":        sc2,
                "sc1":        sc1,
                "variable":   var,
                "units":      units,
                "daily_mean": round(st["daily_mean"], 6),
                "daily_std":  round(st["daily_std"],  6),
                "daily_p10":  round(st["daily_p10"],  6),
                "daily_p25":  round(st["daily_p25"],  6),
                "daily_p50":  round(st["daily_p50"],  6),
                "daily_p75":  round(st["daily_p75"],  6),
                "daily_p90":  round(st["daily_p90"],  6),
            })
    return pd.DataFrame(rows)


def _build_hourly_csv(all_stats: dict) -> pd.DataFrame:
    """
    Build a tidy full-period hourly-stats DataFrame (N_HOURS rows per var/pair).

    Columns: pair, pair_label, variable, units,
             hour_index (0…N_HOURS-1), hourly_mean, hourly_std
    Only includes time-varying variables (those with 'hourly_mean' in stats).
    """
    rows = []
    for (sc2, sc1, label, short), var_stats in all_stats.items():
        for var, st in var_stats.items():
            if "hourly_mean" not in st:
                continue
            meta  = config.DESIGN_PARAM_META.get(var) or config.VAR_META.get(var, {})
            units = meta.get("units", "–")
            for h in range(config.N_HOURS):
                rows.append({
                    "pair":        short,
                    "pair_label":  label,
                    "sc2":         sc2,
                    "sc1":         sc1,
                    "variable":    var,
                    "units":       units,
                    "hour_index":  h,
                    "hourly_mean": round(float(st["hourly_mean"][h]), 6),
                    "hourly_std":  round(float(st["hourly_std"][h]),  6),
                })
    return pd.DataFrame(rows)


def _build_diurnal_csv(all_stats: dict) -> pd.DataFrame:
    """
    Build a tidy mean-diurnal-cycle DataFrame (24 rows per var/pair).

    For a single day  (N_HOURS=24):  diurnal == hourly unchanged.
    For N days        (N_HOURS=N*24): averaged across all N days.

    Columns: pair, pair_label, variable, units,
             hour_pdt (0–23), diurnal_mean, diurnal_std
    """
    rows = []
    for (sc2, sc1, label, short), var_stats in all_stats.items():
        for var, st in var_stats.items():
            if "diurnal_mean" not in st:
                continue
            meta  = config.DESIGN_PARAM_META.get(var) or config.VAR_META.get(var, {})
            units = meta.get("units", "–")
            for h in range(24):
                rows.append({
                    "pair":         short,
                    "pair_label":   label,
                    "sc2":          sc2,
                    "sc1":          sc1,
                    "variable":     var,
                    "units":        units,
                    "hour_pdt":     h,
                    "diurnal_mean": round(float(st["diurnal_mean"][h]), 6),
                    "diurnal_std":  round(float(st["diurnal_std"][h]),  6),
                })
    return pd.DataFrame(rows)


# ── Main computation ─────────────────────────────────────────────────────────

def compute_pair_impact(
    sc2: str,
    sc1: str,
    label: str,
    short: str,
    mask: np.ndarray,
    force_recompute: bool = False,
) -> tuple[dict, dict]:
    """
    Compute sc2 - sc1 for all variables and spatial stats over the mask.

    Loads cached diff arrays if available (avoids re-reading ~280 GB of files).

    Parameters
    ----------
    sc2, sc1        : scenario IDs
    label, short    : display name and short key for this pair
    mask            : (ny, nx) bool analysis mask
    force_recompute : ignore cache and recompute from wrfout

    Returns
    -------
    (diffs, stats)
        diffs : varname → (24, ny, nx) or (ny, nx) float32
        stats : varname → dict of urban spatial statistics
    """
    if cache_exists(short) and not force_recompute:
        print(f"  [{short}] Loading from cache: {_cache_path(short).name}")
        diffs = _load_cache(short)
    else:
        print(f"  [{short}] Loading {sc2} ...", end="", flush=True)
        t0 = time.time()
        data2, design2 = _load_scenario(sc2)
        print(f" {time.time()-t0:.0f}s  |  Loading {sc1} ...", end="", flush=True)

        t0 = time.time()
        data1, design1 = _load_scenario(sc1)
        print(f" {time.time()-t0:.0f}s", flush=True)

        print(f"  [{short}] Computing differences ...", end="", flush=True)
        t0 = time.time()
        diffs = _diff_dicts({**data2, **design2}, {**data1, **design1})
        print(f" {time.time()-t0:.1f}s", flush=True)

        print(f"  [{short}] Caching to disk ...", end="", flush=True)
        _save_cache(short, diffs)
        print(" done", flush=True)

    print(f"  [{short}] Computing spatial stats ...", end="", flush=True)
    t0 = time.time()
    stats = _compute_stats(diffs, mask)
    print(f" {time.time()-t0:.1f}s", flush=True)

    return diffs, stats


def compute_all_impacts(
    force_recompute: bool = False,
) -> tuple[dict, dict]:
    """
    Compute impacts for all 6 scenario pairs.

    Parameters
    ----------
    force_recompute : if True, ignore any cached .npz files

    Returns
    -------
    (impacts, all_stats)
        impacts   : pair_short → {varname: (24, ny, nx) or (ny, nx) diff array}
        all_stats : (sc2, sc1, label, short) → {varname: stats_dict}

    Side effects
    ------------
    Writes:
        outputs/cache/{short}_diffs.npz      for each pair
        outputs/csv/impact_daily_stats.csv
        outputs/csv/impact_hourly_stats.csv
    """
    config.make_output_dirs()
    mask = load_masks()["analysis_mask"]

    n_urban = mask.sum()
    print(f"\nAnalysis domain: {n_urban:,} urban cells within LA County")
    print(f"Processing {len(config.SCENARIO_PAIRS)} scenario pairs...\n")

    impacts:   dict = {}
    all_stats: dict = {}

    wall_t0 = time.time()

    for sc2, sc1, label, short in config.SCENARIO_PAIRS:
        print(f"{'─'*55}")
        print(f"  Pair: {label}  ({sc2} − {sc1})")

        diffs, stats = compute_pair_impact(
            sc2, sc1, label, short, mask, force_recompute=force_recompute
        )
        impacts[short]                        = diffs
        all_stats[(sc2, sc1, label, short)]   = stats

    wall_elapsed = time.time() - wall_t0
    print(f"\n{'─'*55}")
    print(f"All pairs done in {wall_elapsed:.0f}s")

    # ── Write CSVs ──────────────────────────────────────────────
    print("\nWriting CSVs ...", end="", flush=True)
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)

    daily_df   = _build_daily_csv(all_stats)
    hourly_df  = _build_hourly_csv(all_stats)
    diurnal_df = _build_diurnal_csv(all_stats)

    daily_path   = config.CSV_DIR / "impact_daily_stats.csv"
    hourly_path  = config.CSV_DIR / "impact_hourly_stats.csv"
    diurnal_path = config.CSV_DIR / "impact_diurnal_stats.csv"

    daily_df.to_csv(daily_path,   index=False)
    hourly_df.to_csv(hourly_path,  index=False)
    diurnal_df.to_csv(diurnal_path, index=False)

    print(f" done\n  → {daily_path.name}   ({len(daily_df)} rows)")
    print(f"  → {hourly_path.name}  ({len(hourly_df)} rows)")
    print(f"  → {diurnal_path.name} ({len(diurnal_df)} rows, 24-h mean cycle)")

    return impacts, all_stats


# ── Cache-only reload ────────────────────────────────────────────────────────

def load_cached_impacts() -> dict:
    """
    Reload all cached diff arrays without touching wrfout files.

    Returns
    -------
    dict  pair_short → {varname: np.ndarray}

    Raises
    ------
    FileNotFoundError if any pair cache is missing (run compute_all_impacts first).
    """
    impacts = {}
    for _, _, _, short in config.SCENARIO_PAIRS:
        path = _cache_path(short)
        if not path.exists():
            raise FileNotFoundError(
                f"Cache not found for pair '{short}': {path}\n"
                "Run compute_all_impacts() first."
            )
        impacts[short] = _load_cache(short)
    return impacts


# ── CLDFRA cache patch ────────────────────────────────────────────────────────

def patch_cache_with_cldfra() -> None:
    """
    Add CLDFRA (low-level cloud fraction, mean of bottom 5 model levels)
    to every existing pair cache.

    Only reads CLDFRA from the 7 wrfout files — all other cached variables
    are untouched.  Also appends CLDFRA rows to all three CSVs (daily,
    hourly, diurnal).

    Raises FileNotFoundError if any pair cache is missing (run
    compute_all_impacts() first to build the initial caches).
    """
    mask = load_masks()["analysis_mask"]

    # ── Step 1: load CLDFRA for all 7 scenarios (one file open each) ─────────
    print("\nLoading CLDFRA for all 7 scenarios (mean bottom-5 levels, ~0–2 km) ...")
    sc_cldfra: dict[str, np.ndarray] = {}
    for sc in config.SCENARIOS:
        print(f"  {sc:6s} ...", end="", flush=True)
        import time as _time
        t0 = _time.time()
        sc_cldfra[sc] = load_cldfra(sc)
        print(f" {_time.time()-t0:.0f}s  shape={sc_cldfra[sc].shape}", flush=True)

    # ── Step 2: patch each pair's .npz cache ─────────────────────────────────
    print("\nPatching .npz caches ...")
    new_daily_rows         = []
    new_hourly_rows        = []
    _cldfra_stats_per_pair = {}   # keyed by (sc2, sc1, label, short)

    for sc2, sc1, label, short in config.SCENARIO_PAIRS:
        path = _cache_path(short)
        if not path.exists():
            raise FileNotFoundError(
                f"Cache not found for '{short}': {path}\n"
                "Run compute_all_impacts() first."
            )
        # Load existing cache, add CLDFRA diff, re-save
        existing = _load_cache(short)
        cldfra_diff = sc_cldfra[sc2].astype(np.float32) - sc_cldfra[sc1].astype(np.float32)
        existing["CLDFRA"] = cldfra_diff
        _save_cache(short, existing)

        # Compute stats and store for diurnal CSV building
        st = urban_stats(cldfra_diff, mask)
        _cldfra_stats_per_pair[(sc2, sc1, label, short)] = st

        meta  = config.VAR_META.get("CLDFRA", {})
        units = meta.get("units", "–")

        new_daily_rows.append({
            "pair": short, "pair_label": label, "sc2": sc2, "sc1": sc1,
            "variable": "CLDFRA", "units": units,
            "daily_mean": round(st["daily_mean"], 6),
            "daily_std":  round(st["daily_std"],  6),
            "daily_p10":  round(st["daily_p10"],  6),
            "daily_p25":  round(st["daily_p25"],  6),
            "daily_p50":  round(st["daily_p50"],  6),
            "daily_p75":  round(st["daily_p75"],  6),
            "daily_p90":  round(st["daily_p90"],  6),
        })
        for h in range(config.N_HOURS):
            new_hourly_rows.append({
                "pair": short, "pair_label": label, "sc2": sc2, "sc1": sc1,
                "variable": "CLDFRA", "units": units,
                "hour_index": h,
                "hourly_mean": round(float(st["hourly_mean"][h]), 6),
                "hourly_std":  round(float(st["hourly_std"][h]),  6),
            })

        print(f"  [{short}] CLDFRA diff cached  "
              f"(urban mean={st['daily_mean']:.4f}  std={st['daily_std']:.4f})")

    # ── Step 3: append to CSVs (daily, hourly, diurnal) ──────────────────────
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)

    daily_path   = config.CSV_DIR / "impact_daily_stats.csv"
    hourly_path  = config.CSV_DIR / "impact_hourly_stats.csv"
    diurnal_path = config.CSV_DIR / "impact_diurnal_stats.csv"

    # Build diurnal rows from the per-pair stats (computed above via urban_stats)
    new_diurnal_rows = []
    for (sc2, sc1, label, short), st in _cldfra_stats_per_pair.items():
        if "diurnal_mean" not in st:
            continue
        meta  = config.VAR_META.get("CLDFRA", {})
        units = meta.get("units", "–")
        for h in range(24):
            new_diurnal_rows.append({
                "pair": short, "pair_label": label, "sc2": sc2, "sc1": sc1,
                "variable": "CLDFRA", "units": units,
                "hour_pdt":     h,
                "diurnal_mean": round(float(st["diurnal_mean"][h]), 6),
                "diurnal_std":  round(float(st["diurnal_std"][h]),  6),
            })

    pd.concat(
        [pd.read_csv(daily_path),  pd.DataFrame(new_daily_rows)],
        ignore_index=True
    ).to_csv(daily_path, index=False)

    pd.concat(
        [pd.read_csv(hourly_path), pd.DataFrame(new_hourly_rows)],
        ignore_index=True
    ).to_csv(hourly_path, index=False)

    if new_diurnal_rows:
        existing_diurnal = pd.read_csv(diurnal_path) if diurnal_path.exists() else pd.DataFrame()
        pd.concat(
            [existing_diurnal, pd.DataFrame(new_diurnal_rows)],
            ignore_index=True
        ).to_csv(diurnal_path, index=False)

    print(f"\nCSVs updated:")
    print(f"  {daily_path.name}   (+{len(new_daily_rows)} rows)")
    print(f"  {hourly_path.name}  (+{len(new_hourly_rows)} rows)")
    print(f"  {diurnal_path.name} (+{len(new_diurnal_rows)} rows)")
    print("CLDFRA patch complete.")


# ── General variable patch ────────────────────────────────────────────────────

def patch_cache_with_var(varname: str) -> None:
    """
    Add a single standard 2D variable to every existing pair cache.

    Reads *varname* from the analysis window of each scenario's wrfout file
    using load_var(), computes sc2-sc1 diffs, patches all 6 .npz caches, and
    updates all three CSVs (daily, hourly, diurnal).

    Intended for adding new variables without a full recompute (~115s per
    scenario vs ~2300s for a full run).

    Parameters
    ----------
    varname : WRF variable name to patch in (e.g. "SWUPT")
    """
    from utils.wrf_io import load_var

    mask = load_masks()["analysis_mask"]

    # ── Step 1: load varname for all 7 scenarios ──────────────────────────
    print(f"\nLoading {varname} for all 7 scenarios ...")
    import time as _time
    sc_data: dict[str, np.ndarray] = {}
    for sc in config.SCENARIOS:
        print(f"  {sc:6s} ...", end="", flush=True)
        t0 = _time.time()
        sc_data[sc] = load_var(sc, varname)
        print(f" {_time.time()-t0:.0f}s  shape={sc_data[sc].shape}", flush=True)

    # ── Step 2: patch each pair's .npz cache ─────────────────────────────
    print("\nPatching .npz caches ...")
    new_daily_rows  = []
    new_hourly_rows = []
    _stats_per_pair = {}

    for sc2, sc1, label, short in config.SCENARIO_PAIRS:
        path = _cache_path(short)
        if not path.exists():
            raise FileNotFoundError(
                f"Cache not found for '{short}': {path}\n"
                "Run compute_all_impacts() first."
            )
        existing = _load_cache(short)
        diff = sc_data[sc2].astype(np.float32) - sc_data[sc1].astype(np.float32)
        existing[varname] = diff
        _save_cache(short, existing)

        st = urban_stats(diff, mask)
        _stats_per_pair[(sc2, sc1, label, short)] = st

        meta  = config.VAR_META.get(varname, {})
        units = meta.get("units", "–")
        new_daily_rows.append({
            "pair": short, "pair_label": label, "sc2": sc2, "sc1": sc1,
            "variable": varname, "units": units,
            "daily_mean": round(st["daily_mean"], 6),
            "daily_std":  round(st["daily_std"],  6),
            "daily_p10":  round(st["daily_p10"],  6),
            "daily_p25":  round(st["daily_p25"],  6),
            "daily_p50":  round(st["daily_p50"],  6),
            "daily_p75":  round(st["daily_p75"],  6),
            "daily_p90":  round(st["daily_p90"],  6),
        })
        for h in range(config.N_HOURS):
            new_hourly_rows.append({
                "pair": short, "pair_label": label, "sc2": sc2, "sc1": sc1,
                "variable": varname, "units": units,
                "hour_index":  h,
                "hourly_mean": round(float(st["hourly_mean"][h]), 6),
                "hourly_std":  round(float(st["hourly_std"][h]),  6),
            })
        print(f"  [{short}] {varname} diff cached  "
              f"(urban mean={st['daily_mean']:.4f}  std={st['daily_std']:.4f})")

    # ── Step 3: append to CSVs ────────────────────────────────────────────
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    daily_path   = config.CSV_DIR / "impact_daily_stats.csv"
    hourly_path  = config.CSV_DIR / "impact_hourly_stats.csv"
    diurnal_path = config.CSV_DIR / "impact_diurnal_stats.csv"

    new_diurnal_rows = []
    meta  = config.VAR_META.get(varname, {})
    units = meta.get("units", "–")
    for (sc2, sc1, label, short), st in _stats_per_pair.items():
        if "diurnal_mean" not in st:
            continue
        for h in range(24):
            new_diurnal_rows.append({
                "pair": short, "pair_label": label, "sc2": sc2, "sc1": sc1,
                "variable": varname, "units": units,
                "hour_pdt":     h,
                "diurnal_mean": round(float(st["diurnal_mean"][h]), 6),
                "diurnal_std":  round(float(st["diurnal_std"][h]),  6),
            })

    import pandas as pd
    pd.concat([pd.read_csv(daily_path),  pd.DataFrame(new_daily_rows)],
              ignore_index=True).to_csv(daily_path, index=False)
    pd.concat([pd.read_csv(hourly_path), pd.DataFrame(new_hourly_rows)],
              ignore_index=True).to_csv(hourly_path, index=False)
    if new_diurnal_rows:
        existing_d = pd.read_csv(diurnal_path) if diurnal_path.exists() else pd.DataFrame()
        pd.concat([existing_d, pd.DataFrame(new_diurnal_rows)],
                  ignore_index=True).to_csv(diurnal_path, index=False)

    print(f"\nCSVs updated with {varname}:")
    print(f"  {daily_path.name}   (+{len(new_daily_rows)} rows)")
    print(f"  {hourly_path.name}  (+{len(new_hourly_rows)} rows)")
    print(f"  {diurnal_path.name} (+{len(new_diurnal_rows)} rows)")
    print(f"{varname} patch complete.")


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compute WRF scenario impacts.")
    parser.add_argument(
        "--force", action="store_true",
        help="Ignore cached .npz files and recompute from wrfout."
    )
    parser.add_argument(
        "--patch-cldfra", action="store_true",
        help="Add CLDFRA (low-level cloud fraction, mean bottom-5 levels) to existing caches without full recompute."
    )
    parser.add_argument(
        "--patch-var", metavar="VARNAME",
        help="Add a single 2D variable to existing caches without full recompute (e.g. --patch-var SWUPT)."
    )
    args = parser.parse_args()

    if args.patch_cldfra:
        patch_cache_with_cldfra()
        sys.exit(0)

    if args.patch_var:
        patch_cache_with_var(args.patch_var)
        sys.exit(0)

    impacts, stats = compute_all_impacts(force_recompute=args.force)

    print("\nVariable summary (daily spatial mean over urban LA County):")
    print(f"{'Pair':<14} {'Variable':<12} {'Mean':>10} {'Std':>10}")
    print("─" * 50)
    for (sc2, sc1, label, short), var_stats in stats.items():
        for var in ["T2", "TSK", "HFX", "LH", "GRDFLX"]:
            if var in var_stats:
                st = var_stats[var]
                print(f"{label:<14} {var:<12} {st['daily_mean']:>10.4f} {st['daily_std']:>10.4f}")
