# Workflow — Main-Text Figure Reproduction

This document describes how to reproduce the **main-text figures** from:

> Vahmani et al. (2026). *Decomposition of urban and environmental factors
> contributing to the July 2018 Los Angeles heatwave.*

This workflow does **not** reproduce the WRF simulations from scratch.

---

## Setup

### 1. Clone and enter the repository

```bash
git clone https://github.com/pvahmani/vahmani-etal_2026_urbanclimate.git
cd vahmani-etal_2026_urbanclimate
```

### 2. Create the Python environment

```bash
conda env create -f environment/environment.yml
conda activate urbanclimate
```

### 3. Set paths in `code/config.py`

Open `code/config.py` and update the two path variables near the top:

```python
MAINDIR = Path("/path/to/wrf/scenario/outputs/")  # parent of 7b/, 84/, 83/, …
WORKDIR = Path("/path/to/this/repo/")              # root of the cloned repo
```

Everything else is derived from these two variables.

---

## Level A — From processed CSVs (no WRF data required)

The pre-computed statistical summaries in `data/processed/` are sufficient to
regenerate most main-text figures. Run the following from the `code/` directory:

```bash
cd code

# Main attribution figures (bars, spatial maps, diurnal cycles)
python run_plots.py

# Thermodynamic-effect decomposition figure (D1)
python regen_decomp_figures.py

# Methods and domain-overview figures
python create_methods_figures.py
```

### What gets generated

| Script | Figures produced |
|---|---|
| `run_plots.py` | Factor-attribution bar charts, spatial impact maps, mean diurnal cycle plots, absolute-value bar/spatial/diurnal figures, heat-exposure bars, wind roses |
| `regen_decomp_figures.py` | D1: grouped-bar decomposition of thermodynamic effect into atmosphere-only and SST-only components |
| `create_methods_figures.py` | WRF nesting-domain map, CONUS context map, study-design schematic |

Figures are written to `outputs/` within `WORKDIR`.

**Note on heat-exposure figures:** `run_plots.py` calls `heat_exposure_bars.py`,
which requires a population-density file at `data/population/pop_worldpop_on_wrf.nc`
(WorldPop 2018, regridded to WRF d03 grid). This file is not included in the
repository because it exceeds the lightweight-data threshold. If heat-exposure
figures are among the target main-text figures, obtain the population file
separately and place it at that path before running. All other figures in
`run_plots.py` do not require it.

---

## Level B — From raw WRF outputs (full pipeline)

Requires access to the seven WRF d03 simulation files (128–175 GB each).
Contact the corresponding author or consult the archived-data DOI in the README
for access.

### Step 1: Verify WRF files are accessible

```bash
cd code
python -c "
import config
for s in ['7b', '84', '83', '82b', '81b', '7c1', '7c', '7c_SST']:
    p = config.wrfout_path(s)
    print(p, '— exists:', p.exists())
"
```

### Step 2: Compute impact statistics

```bash
python -m analysis.compute_impacts      # ~30 min; writes outputs/cache/ + outputs/csv/
python -m analysis.compute_absolute     # ~20 min
python -m analysis.compute_heat_metrics # < 1 min
```

These scripts produce the same CSV files that are already provided in
`data/processed/`. Skip this step if using the pre-computed CSVs.

### Step 3: Run figure scripts

Same as Level A above.

---

## Output directory structure

```
outputs/                                   (written to WORKDIR/outputs/)
├── figures_TGW_corrected_final/           ← canonical final figures
│   ├── bar_plots/
│   ├── spatial_maps/
│   ├── diurnal/
│   ├── time_series/
│   ├── spatial_maps_LAurban/
│   ├── D1_TGW_decomposition_summary_maintext.png
│   └── D2_TGW_decomposition_daily_SI.png
├── methods_overview_figures/
├── csv/                                   ← statistical summaries
└── cache/                                 ← large binary caches (not in git)
```

---

## Scenario reference

| Scenario ID | Label | Urban form | Atmosphere | SST |
|---|---|---|---|---|
| `84` | No-Urban | Natural land use | Present-day | Present-day |
| `83` | Built | Impervious only | Present-day | Present-day |
| `82b` | Built+AH | + Anthropogenic heat | Present-day | Present-day |
| `81b` | Built+AH+Veg | + Urban vegetation | Present-day | Present-day |
| `7b` / `7c1` | BAHVI | Full present-day urban | Present-day | Present-day |
| `7c` | BAHVI-PIA | Full present-day urban | Preindustrial | Present-day |
| `7c_SST` | BAHVI-PI | Full present-day urban | Preindustrial | Preindustrial |
