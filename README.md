# vahmani-etal_2026_urbanclimate

[![License: BSD-2-Clause](https://img.shields.io/badge/License-BSD_2--Clause-blue.svg)](LICENSE)

---

## Overview

This is a **minimal reproducibility package** for:

> **Vahmani et al. (2026).** *Decomposition of urban and environmental factors
> contributing to the July 2018 Los Angeles heatwave.*
> Journal TBD. DOI: `TODO`

**Scope:** This repository supports reproducibility of the **main-text figures
and core analysis** only. It does not reproduce the WRF simulations from
scratch, and it does not include supplementary figure scripts or investigative
analyses.

---

## Placeholders — update before publication

| Item | Status |
|---|---|
| **Repository DOI** | `TODO — add upon Zenodo deposit` |
| **Archived WRF data DOI** | `TODO — add upon ESS-DIVE / Zenodo archive` |
| **Manuscript DOI** | `TODO — add upon publication` |
| **Journal / volume / pages** | `TODO` |
| **IMMM-SFA transfer** | `TODO — repo may move to https://github.com/IMMM-SFA/` |
| **Co-authors in CITATION.cff** | `TODO — fill in remaining authors and ORCIDs` |

---

## Repository structure

```
vahmani-etal_2026_urbanclimate/
├── README.md
├── CITATION.cff
├── LICENSE
├── .gitignore
├── code/
│   ├── config.py                   # Central config: paths, scenarios, variables
│   ├── run_plots.py                # Master driver — generates all main figures
│   ├── regen_decomp_figures.py     # Thermodynamic-effect decomposition figure (D1)
│   ├── create_methods_figures.py   # Methods and domain overview figures
│   ├── analysis/
│   │   ├── compute_impacts.py      # Compute 6-factor attribution differences from WRF
│   │   ├── compute_absolute.py     # Load absolute-value fields for reference scenarios
│   │   └── compute_heat_metrics.py # Daily ΔT, degree-hours, heat-exposure metrics
│   ├── plots/
│   │   ├── bar_plots.py            # Factor-attribution horizontal bar charts
│   │   ├── bar_plots_abs.py        # Absolute-value bar charts for reference scenarios
│   │   ├── spatial_maps.py         # 2D spatial impact maps (one per factor)
│   │   ├── spatial_maps_abs.py     # 2D absolute and anomaly spatial maps
│   │   ├── time_series.py          # Mean diurnal-cycle figures (impact)
│   │   ├── time_series_abs.py      # Mean diurnal-cycle figures (absolute)
│   │   ├── heat_exposure_bars.py   # Heat-exposure bar figures
│   │   ├── wind_analysis.py        # Wind-direction roses and wind-speed impact
│   │   └── plot_utils.py           # Shared plotting utilities
│   └── utils/
│       ├── wrf_io.py               # Efficient partial-read I/O for WRF NetCDF files
│       └── masks.py                # Spatial mask loader and urban-mean utilities
├── data/
│   ├── README.md                   # Describes what is and is not in this repo
│   ├── masks/
│   │   ├── la_county_mask.nc       # LA County boundary mask on WRF d03 grid (23 KB)
│   │   └── urban_metro_mask.nc     # Urban metro analysis mask on WRF d03 grid (29 KB)
│   └── processed/
│       ├── impact_daily_stats.csv      # Daily-mean impact per factor × variable (17 KB)
│       ├── impact_diurnal_stats.csv    # Mean diurnal cycle of impacts (207 KB)
│       ├── absolute_daily_stats.csv    # Daily-mean absolute values, reference scenarios (11 KB)
│       ├── absolute_diurnal_stats.csv  # Mean diurnal cycle, reference scenarios (128 KB)
│       └── heat_metrics_daily.csv      # ΔT, degree-hours, heat exposure per day (4 KB)
├── environment/
│   └── environment.yml             # Conda environment (Python 3.10)
└── workflow/
    └── WORKFLOW.md                 # Step-by-step figure-reproduction instructions
```

---

## What is NOT in this repository

- **WRF simulation outputs** (~1 TB across 7 scenarios). These will be archived
  and linked here once a data DOI is assigned. See `data/README.md`.
- **Supplementary figure scripts** (mechanism investigation, robustness checks,
  nesting analysis, marine-entry analysis, anthropogenic-heat characterisation).
- **Exploratory or intermediate analysis scripts.**
- **Large binary caches** (~19 GB `.npz` files) generated from the WRF outputs.
- **Population density grid** — required if heat-exposure figures are included
  in the main text; obtain from WorldPop (https://www.worldpop.org/) and place
  at `data/population/pop_worldpop_on_wrf.nc` after regridding to the WRF d03
  grid. See `data/README.md` for details.

---

## Reproducing the main-text figures

### From the processed CSVs (no WRF data needed)

The `data/processed/` directory contains pre-computed statistical summaries
that are sufficient to regenerate the main attribution and diurnal figures
without access to the raw WRF outputs.

```bash
# 1. Create and activate the environment
conda env create -f environment/environment.yml
conda activate urbanclimate

# 2. Edit the two path variables at the top of code/config.py:
#      MAINDIR = Path("/path/to/wrf/scenario/outputs/")
#      WORKDIR = Path("/path/to/this/repo/")

# 3. Generate main figures
cd code
python run_plots.py                  # attribution bars, spatial maps, diurnal figures
python regen_decomp_figures.py       # thermodynamic-effect decomposition figure
python create_methods_figures.py     # methods and domain figures
```

Output figures are written to `outputs/` within `WORKDIR`.

### From the raw WRF outputs (full reproduction)

See `workflow/WORKFLOW.md` for the complete pipeline starting from the WRF
simulation files.

---

## Study design

Seven WRF-BEP simulations at 0.44 km resolution over Los Angeles, July 2018,
decomposing the urban heat island into six factors:

| Factor | Scenario pair |
|---|---|
| Built Surfaces | `83 − 84` |
| Anthropogenic Heat | `82b − 83` |
| Vegetation | `81b − 82b` |
| Irrigation | `7b − 81b` |
| Total Urbanization | `7b − 84` |
| Thermodynamic effect | `7c1 − 7c_SST` (present-day minus preindustrial climate) |

---

## Environment

Python 3.10. Create the conda environment from `environment/environment.yml`.

---

## Citation

Please cite both the paper and this code repository. See `CITATION.cff` for
machine-readable metadata.

```
Vahmani et al. (2026). Decomposition of urban and environmental factors
contributing to the July 2018 Los Angeles heatwave. [Journal TBD]. DOI: TODO
```

---

## License

BSD 2-Clause. See `LICENSE`.

---

## Contact

Pouya Vahmani — pvahmani@lbl.gov  
Lawrence Berkeley National Laboratory

---

## Acknowledgements

*TODO: update to match final manuscript acknowledgements.*

This research was supported by the U.S. Department of Energy, Office of Science,
as part of research in MultiSector Dynamics, Earth and Environmental System
Modeling Program. Simulations were performed at the National Energy Research
Scientific Computing Center (NERSC).
