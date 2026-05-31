#!/global/homes/p/pvahmani/conda_envs/wrfenv/bin/python
"""
run_plots.py — Master plotting script.

Generates all figures in one session; all output lands in a single
timestamped folder: outputs/figures_YYYYMMDD_HHMM/

Usage:
    python run_plots.py [--bars] [--maps] [--ts] [--abs] [--session-dir DIR]

Flags:
    --bars        impact bar plots only
    --maps        impact spatial maps only
    --ts          impact time series / diurnal only
    --abs         absolute-value plots only (bar + spatial + diurnal)
    (no flags → run everything: impact plots + absolute plots)

    --session-dir DIR
                  Write into an existing timestamped folder rather than
                  creating a new one.  DIR can be a full path or a name
                  relative to outputs/ (e.g. figures_20260217_1811).
"""

import sys
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bars",        action="store_true", help="Impact bar plots")
    parser.add_argument("--maps",        action="store_true", help="Impact spatial maps")
    parser.add_argument("--ts",          action="store_true", help="Impact time series")
    parser.add_argument("--abs",         action="store_true", help="Absolute-value plots")
    parser.add_argument(
        "--session-dir", default=None, metavar="DIR",
        help="Use existing session folder instead of creating a new timestamped one."
    )
    args = parser.parse_args()

    # ── Pin session folder (must happen before get_session_figdir is called) ─
    if args.session_dir:
        p = Path(args.session_dir)
        if not p.is_absolute():
            p = config.OUTDIR / p
        config.set_session_figdir(p)

    # Trigger folder creation once so all modules share the same timestamp
    session = config.get_session_figdir()
    print(f"\nSession output folder:\n  {session}\n")

    run_impact = args.bars or args.maps or args.ts
    run_abs    = args.abs
    run_all    = not (run_impact or run_abs)   # no flags → everything

    t0 = time.time()

    # ── Impact: Bar plots ─────────────────────────────────────
    if run_all or args.bars:
        print("=" * 55)
        print("BAR PLOTS")
        print("=" * 55)
        from plots.bar_plots import plot_all_bars
        plot_all_bars()
        print()

        # Wind direction + ΔWSPD analysis
        from plots.wind_analysis import plot_wind_analysis
        plot_wind_analysis()
        print()

    # ── Impact: Spatial maps ──────────────────────────────────
    if run_all or args.maps:
        print("=" * 55)
        print("SPATIAL MAPS")
        print("=" * 55)
        from plots.spatial_maps import plot_all_spatial_maps
        plot_all_spatial_maps()
        print()

    # ── Impact: Diurnal (mean 24-h cycle) ────────────────────
    if run_all or args.ts:
        print("=" * 55)
        print("DIURNAL PLOTS (mean cycle)")
        print("=" * 55)
        from plots.time_series import plot_all_diurnal
        plot_all_diurnal()
        print()

    # ── Impact: Full time series ──────────────────────────────
    if run_all or args.ts:
        print("=" * 55)
        print("FULL TIME SERIES")
        print("=" * 55)
        from plots.time_series import plot_all_time_series
        plot_all_time_series()
        print()

    # ── Heat exposure bars ────────────────────────────────────
    if run_all or args.bars:
        print("=" * 55)
        print("HEAT EXPOSURE BARS")
        print("=" * 55)
        from plots.heat_exposure_bars import plot_all_heat_exposure
        plot_all_heat_exposure()
        print()

    # ── Absolute: load/cache scenarios ───────────────────────
    if run_all or run_abs:
        print("=" * 55)
        print("ABSOLUTE VALUES — Loading scenarios")
        print("=" * 55)
        from analysis.compute_absolute import load_absolute_scenarios
        load_absolute_scenarios()
        print()

    # ── Absolute: Bar plots ───────────────────────────────────
    if run_all or run_abs:
        print("=" * 55)
        print("ABSOLUTE BAR PLOTS")
        print("=" * 55)
        from plots.bar_plots_abs import plot_all_abs_bars
        plot_all_abs_bars()
        print()

    # ── Absolute: Spatial maps ────────────────────────────────
    if run_all or run_abs:
        print("=" * 55)
        print("ABSOLUTE SPATIAL MAPS")
        print("=" * 55)
        from plots.spatial_maps_abs import plot_all_abs_spatial_maps
        plot_all_abs_spatial_maps()
        print()

    # ── Absolute: 7b-only design input maps ──────────────────
    if run_all or run_abs:
        print("=" * 55)
        print("7B DESIGN INPUT MAPS")
        print("=" * 55)
        from plots.spatial_maps_abs import (plot_7b_design_maps,
                                             plot_t2_daily_maps,
                                             plot_t2_multirow_anomaly)
        plot_7b_design_maps()
        print()
        print("=" * 55)
        print("T2 DAILY MAPS (10-day strip)")
        print("=" * 55)
        plot_t2_daily_maps()
        print()
        print("=" * 55)
        print("T2 MULTI-ROW ANOMALY FIGURES")
        print("=" * 55)
        plot_t2_multirow_anomaly()
        print()

    # ── Absolute: Diurnal cycles ──────────────────────────────
    if run_all or run_abs:
        print("=" * 55)
        print("ABSOLUTE DIURNAL PLOTS")
        print("=" * 55)
        from plots.time_series_abs import plot_all_abs_diurnal
        plot_all_abs_diurnal()
        print()

    # ── Absolute: Full time series ────────────────────────────
    if run_all or run_abs:
        print("=" * 55)
        print("ABSOLUTE FULL TIME SERIES")
        print("=" * 55)
        from plots.time_series_abs import plot_all_abs_time_series
        plot_all_abs_time_series()
        print()

    elapsed = time.time() - t0
    print("=" * 55)
    print(f"All plots done in {elapsed:.0f}s")
    print(f"Output: {session}")


if __name__ == "__main__":
    main()
