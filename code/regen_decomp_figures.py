"""
regen_decomp_figures.py — Regenerate only D1 and D2 decomposition figures
with updated "thermodynamic effect" terminology. Loads T2 from WRF files
directly (fast — only one variable) without redoing full cache computation.
"""
import sys, numpy as np, netCDF4 as nc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime as DT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from utils.wrf_io import find_analysis_period_indices
from utils.masks import load_masks

MAINDIR    = config.MAINDIR
WORKDIR    = config.WORKDIR
DECOMP_DIR = WORKDIR / "outputs" / "tgw_decomposition"
OUTDIR_NEW = WORKDIR / "outputs" / "figures_TGW_corrected_final"
DECOMP_DIR.mkdir(parents=True, exist_ok=True)
OUTDIR_NEW.mkdir(parents=True, exist_ok=True)

SC_PRESENT = "7c1"
SC_PI_ATM  = "7c"
SC_PI_FULL = "7c_SST"
path_pi_full = MAINDIR / SC_PI_FULL / "wrfout_d03_2018-06-30_00:00:00"

mask = load_masks()["analysis_mask"]

def daily_urban_T2(scenario, path_override=None):
    p = path_override or config.wrfout_path(scenario)
    idx = find_analysis_period_indices(p)
    with nc.Dataset(str(p)) as ds:
        times = [''.join(t.astype(str)) for t in ds.variables["Times"][:]]
    times_dt = [DT.strptime(t, "%Y-%m-%d_%H:%M:%S") for t in times]
    vals = {}
    for d in range(1, 11):
        target = DT(2018, 7, d)
        dm = [i for i, t in enumerate(times_dt[idx[0]:idx[1]]) if t.date() == target.date()]
        if not dm:
            vals[f"Jul{d:02d}"] = float("nan"); continue
        with nc.Dataset(str(p)) as ds:
            absolute_idx = [i + idx[0] for i in dm]
            arr = np.array(ds.variables["T2"][absolute_idx], dtype=np.float32)
        vals[f"Jul{d:02d}"] = float(arr[:, mask].mean())
    return vals

print("Loading T2 for decomposition ...")
T2_7c1    = daily_urban_T2(SC_PRESENT)
T2_7c     = daily_urban_T2(SC_PI_ATM)
T2_7c_SST = daily_urban_T2(SC_PI_FULL, path_pi_full)

days = list(range(1, 11))
atm_daily   = [T2_7c1[f"Jul{d:02d}"] - T2_7c[f"Jul{d:02d}"]     for d in days]
sst_daily   = [T2_7c[f"Jul{d:02d}"]  - T2_7c_SST[f"Jul{d:02d}"] for d in days]
total_daily = [T2_7c1[f"Jul{d:02d}"] - T2_7c_SST[f"Jul{d:02d}"] for d in days]

def period_mean_days(daily_list, days_sel):
    vals = [daily_list[d-1] for d in days_sel if not np.isnan(daily_list[d-1])]
    return np.mean(vals) if vals else float("nan")

atm_j16   = period_mean_days(atm_daily,   range(1, 7))
sst_j16   = period_mean_days(sst_daily,   range(1, 7))
tot_j16   = period_mean_days(total_daily, range(1, 7))
atm_j7    = atm_daily[6];  sst_j7 = sst_daily[6];  tot_j7 = total_daily[6]
atm_j110  = period_mean_days(atm_daily,   range(1, 11))
sst_j110  = period_mean_days(sst_daily,   range(1, 11))
tot_j110  = period_mean_days(total_daily, range(1, 11))

C_ATM   = "#2166AC"
C_SST   = "#D6604D"
C_TOTAL = "#4DAC26"

# ── Figure D1 ────────────────────────────────────────────────────────────────
print("Generating D1 ...")
fig, ax = plt.subplots(figsize=(7, 4.5))
period_labels = ["Jul 1–6\n(background)", "Jul 7\n(heatwave)", "Jul 1–10\n(mean)"]
atm_vals   = [atm_j16, atm_j7, atm_j110]
sst_vals   = [sst_j16, sst_j7, sst_j110]
total_vals = [tot_j16, tot_j7, tot_j110]
x = np.arange(3); w = 0.22
ax.bar(x - w,   atm_vals,   w, label="Atmosphere-only thermodynamic effect\n(BAHVI − BAHVI-PIA)",
       color=C_ATM,   edgecolor="k", lw=0.6, zorder=3)
ax.bar(x,       sst_vals,   w, label="SST-only thermodynamic effect\n(BAHVI-PIA − BAHVI-PI)",
       color=C_SST,   edgecolor="k", lw=0.6, zorder=3)
ax.bar(x + w,   total_vals, w, label="Total thermodynamic effect\n(BAHVI − BAHVI-PI)",
       color=C_TOTAL, edgecolor="k", lw=0.6, zorder=3)
for bars in [ax.containers[0], ax.containers[1], ax.containers[2]]:
    for bar in bars:
        h = bar.get_height()
        off = 0.04 if h >= 0 else -0.06
        va  = "bottom" if h >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width()/2, h + off, f"{h:+.2f}",
                ha="center", va=va, fontsize=7.5, fontweight="bold")
ax.axhline(0, color="k", lw=0.8, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(period_labels, fontsize=10)
ax.set_ylabel("ΔT₂ (K)\n[present-day − preindustrial]", fontsize=10)
ax.set_title("Thermodynamic effect decomposition: Urban LA County 2-m Temperature",
             fontsize=11, fontweight="bold")
ax.grid(axis="y", alpha=0.3, zorder=0)
ymin = min(min(atm_vals), min(sst_vals), min(total_vals)) - 0.3
ymax = max(max(atm_vals), max(sst_vals), max(total_vals)) + 0.3
ax.set_ylim(ymin, ymax)
fig.legend(fontsize=8.5, loc="upper center",
           bbox_to_anchor=(0.5, 0.0), ncol=1, framealpha=0.9)
fig.set_constrained_layout(False)
fig.tight_layout(rect=[0, 0.22, 1, 1])
for p in [OUTDIR_NEW / "D1_TGW_decomposition_summary_maintext.png",
          DECOMP_DIR / "TGW_decomp_maintext_clean.png"]:
    plt.savefig(p, dpi=200, bbox_inches="tight")
plt.close()
print("  D1 saved.")

# ── Figure D2 ────────────────────────────────────────────────────────────────
print("Generating D2 ...")
fig, ax = plt.subplots(figsize=(9, 4.5))
day_lbls = [f"Jul {d}" for d in days]
ax.plot(days, atm_daily,   "o-", color=C_ATM,   lw=2, ms=6,
        label="Atmosphere-only thermodynamic effect  (BAHVI − BAHVI-PIA)")
ax.plot(days, sst_daily,   "s-", color=C_SST,   lw=2, ms=6,
        label="SST-only thermodynamic effect  (BAHVI-PIA − BAHVI-PI)")
ax.plot(days, total_daily, "^-", color=C_TOTAL, lw=2, ms=6,
        label="Total thermodynamic effect  (BAHVI − BAHVI-PI)")
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.axvspan(6.5, 7.5, alpha=0.08, color="orange", label="Jul 7 heatwave")
ax.set_xlabel("July 2018 Day", fontsize=10)
ax.set_ylabel("ΔT₂ (K)\n[present-day − preindustrial]", fontsize=10)
ax.set_title("Daily thermodynamic effect contributions: Urban LA County T₂ (Jul 1–10, 2018)",
             fontsize=11, fontweight="bold")
ax.set_xticks(days)
ax.set_xticklabels(day_lbls, rotation=30, ha="right")
ax.legend(fontsize=9, loc="lower left")
ax.grid(alpha=0.3)
plt.tight_layout()
for p in [OUTDIR_NEW / "D2_TGW_decomposition_daily_SI.png",
          DECOMP_DIR / "TGW_decomp_daily_SI_clean.png"]:
    plt.savefig(p, dpi=200, bbox_inches="tight")
plt.close()
print("  D2 saved.")
print("Done.")
