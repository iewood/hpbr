"""Run-level plots. Run from the run root (folder containing Batch*/ and the CSVs)."""
import glob
import re

import matplotlib
matplotlib.use("Agg")  # HPC / no display
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

import config as cfg
from pow_utils import cumulative_days

# ---- Plots to turn on ----
DISCHARGE_BY_PATH = True
MAX_DISCHARGE_BY_PATH = True
CORE_KEFF = True
BURNUP_CHANGE = True

plt.rcParams.update(cfg.PLOT_RC)


def batch_number(path):
    return int(re.search(r"Batch(\d+)", path).group(1))


# ==========================================
# k_eff and cumulative days from the trimmed res files
# ==========================================
res_files = sorted(
    (p for p in glob.glob(f"./{cfg.BATCH_DIR_PREFIX}*/{cfg.RES_FILE}")
     if cfg.MIN_BATCH <= batch_number(p) <= cfg.MAX_BATCH),
    key=batch_number,
)

keff, keff_err, days = [], [], []
batch_end_days = {}
elapsed = 0.0
for path in res_files:
    b = batch_number(path)
    count = 0
    with open(path) as f:
        for line in f:
            if line.strip().startswith("COL_KEFF"):
                m = re.search(r"=\s*\[\s*([0-9.Ee+-]+)\s+([0-9.Ee+-]+)", line)
                if m:
                    keff.append(float(m.group(1)))
                    keff_err.append(float(m.group(2)))
                    days.append(elapsed + cumulative_days(count))  # count 0 = BOC
                    count += 1
    elapsed += cumulative_days(max(0, count - 1))  # only the steps kept after trimming
    batch_end_days[b] = elapsed

if cfg.MAX_BATCH in batch_end_days:
    print(f"Batch {cfg.MAX_BATCH}: starts Day {batch_end_days.get(cfg.MAX_BATCH - 1, 0.0):.2f}, "
          f"EOC Day {batch_end_days[cfg.MAX_BATCH]:.2f}")
print(f"Total days, Batches {cfg.MIN_BATCH}-{cfg.MAX_BATCH}: {elapsed:.2f}")


def plot_zone_csv(csv_path, out_png, ylabel):
    df = pd.read_csv(csv_path)
    cols, x = [], []
    for b in sorted(batch_end_days):
        h = cfg.batch_header(b)
        if h in df.columns:
            cols.append(h)
            x.append(batch_end_days[b])
    if not cols:
        print(f"No matching batch columns in {csv_path} (are they in {cfg.BURNUP_UNIT}?)")
        return
    plt.figure(figsize=(10, 6))
    for _, row in df.iterrows():
        zone = str(row.iloc[0])
        plt.plot(x, row[cols].astype(float), marker="o", label=zone, color=cfg.ZONE_COLORS.get(zone))
    plt.xlabel("Days")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Plot saved as {out_png}")


if DISCHARGE_BY_PATH:
    plot_zone_csv(cfg.DISCHARGE_CSV, cfg.DISCHARGE_PLOT, f"Mean discharge burnup ({cfg.BURNUP_UNIT})")

if MAX_DISCHARGE_BY_PATH:
    plot_zone_csv(cfg.MAX_DISCHARGE_CSV, cfg.MAX_DISCHARGE_PLOT, f"Max discharge burnup ({cfg.BURNUP_UNIT})")

if CORE_KEFF:
    plt.figure(figsize=(10, 6))
    if cfg.KEFF_ERROR:
        plt.errorbar(days, keff, yerr=keff_err, marker="o", markersize=4, linestyle="-", capsize=3)
    else:
        plt.plot(days, keff, marker="o", markersize=4, linestyle="-")
    plt.xlabel("Days")
    plt.ylabel("COL_KEFF")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(cfg.KEFF_PLOT, dpi=300)
    plt.close()
    print(f"Plot saved as {cfg.KEFF_PLOT}")

if BURNUP_CHANGE:
    df = pd.read_csv(cfg.DELTA_CSV)
    df = df[(df["Batch"] >= cfg.MIN_BATCH) & (df["Batch"] <= cfg.MAX_BATCH)]
    plt.figure(figsize=(10, 6))
    step = int(df["Compare_Step"].dropna().iloc[0]) if "Compare_Step" in df and df["Compare_Step"].notna().any() else cfg.COMPARE_STEP
    for col, label in (("Max_Discharge_Delta", "Largest discharge-zone change"),
                       ("Core_Delta", "Core-average discharge change"),
                       ("Max_Loc_Delta", f"Largest change, any zone (step {step})")):
        if col in df and df[col].notna().any():
            plt.plot(df["Batch"], df[col].abs(), marker="o", label=label)
    plt.yscale("log")
    plt.xlabel("Batch")
    plt.ylabel(f"|ΔBU| between batches ({cfg.BURNUP_UNIT})")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(cfg.DELTA_PLOT, dpi=300)
    plt.close()
    print(f"Plot saved as {cfg.DELTA_PLOT}")