"""
analysis/compute_heat_metrics.py — Daily heat metrics for T2 impact pairs.

For each of the 6 impact pairs and each of the 10 analysis days, computes:

  delta_T_C        (°C)     — urban-mean daily mean ΔT  (uniform spatial weight)
  degree_hours_Ch  (°C·h)   — urban-mean sum of hourly ΔT over 24 h  (= delta_T × 24)
  dh_cap_Ch        (°C·h)   — population-weighted sum of hourly ΔT over 24 h

The first two metrics use equal-area weighting over urban LA County cells.
The third uses WorldPop population density as spatial weights.

Key distinction:
  degree_hours_Ch  → how large is the total 24-h heat dose for the "average cell"?
  dh_cap_Ch        → how large is the total 24-h heat dose for the "average person"?
  The ratio dh_cap / degree_hours reveals whether warming concentrates in dense areas:
    ratio > 1  → warming disproportionately hits high-population zones
    ratio < 1  → warming more pronounced in low-density (e.g. park / industrial) areas

Population data: pop_worldpop_on_wrf.nc  (pop_ppp: people per WRF pixel)

Output CSV
----------
    outputs/csv/heat_metrics_daily.csv

CLI
---
    python analysis/compute_heat_metrics.py [--force]
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import netCDF4 as nc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from analysis.compute_impacts import load_cached_impacts
from utils.masks import load_masks

POP_FILE = config.WORKDIR / "pop_worldpop_on_wrf.nc"

OUT_CSV = config.CSV_DIR / "heat_metrics_daily.csv"


# ── Population loader ──────────────────────────────────────────────────────

def load_population() -> np.ndarray:
    """Load pop_ppp (people per WRF pixel) → (ny, nx) float32 array."""
    ds  = nc.Dataset(str(POP_FILE))
    pop = np.array(ds.variables["pop_ppp"][:]).astype(np.float32)
    ds.close()
    return pop


# ── Core computation ───────────────────────────────────────────────────────

def compute_heat_metrics(force_recompute: bool = False) -> pd.DataFrame:
    """
    Compute daily heat metrics for all 6 impact pairs over 10 analysis days.

    Returns
    -------
    pd.DataFrame  (60 rows: 6 pairs × 10 days)
    Columns:
        pair, pair_label, day, date_pdt,
        delta_T_C          — urban spatial mean of daily mean ΔT  [°C]
        degree_hours_Ch    — Σₕ spatial_mean(ΔT_h)  [°C·h]
        total_exposure_pCh — Σ_cells pop(cell) × Σₕ ΔT(h,cell)  [person·°C·h]
        pop_exposure_ratio — total_exposure / (degree_hours × total_pop)  [–]
    """
    if OUT_CSV.exists() and not force_recompute:
        print(f"  Loading cached heat metrics: {OUT_CSV.name}")
        return pd.read_csv(OUT_CSV)

    print("Loading cached impacts ...")
    impacts = load_cached_impacts()

    print("Loading masks and population ...")
    masks = load_masks()
    mask  = masks["analysis_mask"]          # (ny, nx) bool
    pop   = load_population()               # (ny, nx) float

    pop_urb   = np.maximum(pop[mask], 0)    # (N_urban,) non-negative people/pixel
    total_pop = float(pop_urb.sum())
    if total_pop == 0:
        raise ValueError("Zero total population inside urban mask.")

    print(f"  Urban cells    : {mask.sum():,}")
    print(f"  Urban population: {total_pop:,.0f}")

    # Daily date labels (PDT)
    day0       = datetime(2018, 7, 1)
    day_labels = [(day0 + timedelta(days=d)).strftime("%-d %b")
                  for d in range(config.N_DAYS)]

    rows = []

    for sc2, sc1, long_label, short in config.SCENARIO_PAIRS:
        if "T2" not in impacts[short]:
            print(f"  WARNING: T2 not in impacts['{short}'] — skipping")
            continue

        delta_T2 = impacts[short]["T2"]           # (N_HOURS, ny, nx)

        if delta_T2.shape[0] != config.N_HOURS:
            print(f"  WARNING: {short} T2 has {delta_T2.shape[0]} hours, "
                  f"expected {config.N_HOURS} — skipping")
            continue

        print(f"  {short:12s} ({long_label}) ...", end="", flush=True)

        for d in range(config.N_DAYS):
            h0, h1  = d * 24, d * 24 + 24
            delta   = delta_T2[h0:h1, :, :]      # (24, ny, nx)
            delta_u = delta[:, mask]              # (24, N_urban)

            # Metric 1: uniform spatial mean → daily mean ΔT [°C]
            hourly_means = delta_u.mean(axis=1)   # (24,) spatial mean per hour
            delta_T_C    = float(hourly_means.mean())

            # Metric 2: degree-hours (uniform spatial weighting) [°C·h]
            #   = Σₕ spatial_mean(ΔT_h) = delta_T_C × 24
            deg_h = float(hourly_means.sum())

            # Metric 3: total population exposure [person·°C·h]
            #   = Σ_cells pop(cell) × DH_cell   where DH_cell = Σₕ ΔT(h, cell)
            #   Computed cell-by-cell: captures spatial alignment between
            #   warming magnitude and population density.
            dh_per_cell      = delta_u.sum(axis=0)          # (N_urban,) °C·h per cell
            total_exposure   = float((dh_per_cell * pop_urb).sum())  # person·°C·h

            # Exposure amplification ratio: actual vs. naive (uniform-warming) exposure
            #   ratio > 1 → warming concentrated in high-density areas
            #   ratio < 1 → warming concentrated in low-density areas
            naive_exposure = deg_h * total_pop
            if abs(naive_exposure) > 1e-6:
                ratio = total_exposure / naive_exposure
            else:
                ratio = float("nan")

            rows.append({
                "pair":                short,
                "pair_label":          long_label,
                "day":                 d + 1,
                "date_pdt":            day_labels[d],
                "delta_T_C":           round(delta_T_C,    6),
                "degree_hours_Ch":     round(deg_h,        6),
                "total_exposure_pCh":  round(total_exposure, 2),
                "pop_exposure_ratio":  round(ratio, 6) if ratio == ratio else None,
            })

        print(" done")

    df = pd.DataFrame(rows)
    config.CSV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved → {OUT_CSV.name}  ({len(df)} rows)")
    return df


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Compute daily heat metrics (ΔT, degree-hours, DH-per-capita)."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute even if outputs/csv/heat_metrics_daily.csv already exists."
    )
    args = parser.parse_args()
    compute_heat_metrics(force_recompute=args.force)
