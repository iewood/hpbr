import matplotlib
matplotlib.use("Agg")  # Required for HPC/no display
import glob
import matplotlib.pyplot as plt
import pandas as pd
import re

# ---- Plots To Turn On ----
DISCHARGE_BY_PATH = True
CORE_KEFF = True

# ----- File Paths ----
discharge_bu_file = "discharge_burnups.csv" # for discharge by path
discharge_bu_plot = "discharge_burnups.png" # for discharge by path

core_keff_plot = "COL_KEFF.png" #for core keff plot
res_file_loc = "./Batch*/serpent.inp_res.m"

# ---- Parameters ------
MIN_BATCH = 0
MAX_BATCH = 4
BURNUP_STEPS = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 18.0] # used for core keff plot
KEFF_ERROR = True # have error bars on core keff plot

# --- Discharge Burnups by Path Image ---
if DISCHARGE_BY_PATH:
    df = pd.read_csv(discharge_bu_file)
    path_names = df.iloc[:, 0] # legend from first column
    bu_values = df.iloc[:, (MIN_BATCH+1):(MAX_BATCH+1)] # obtain burnups
    x = range(1, len(bu_values.columns) + 1) # x-axis values = batch numbers

    # plotting
    plt.figure(figsize=(10, 6))
    for i in range(len(df)):
        plt.plot(x, bu_values.iloc[i], label=path_names.iloc[i], marker="o")

    plt.xlabel("Batch Number")
    plt.ylabel("Burnup (MWd/MTU)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(discharge_bu_plot, dpi=300)
    plt.close()

    print(f"Discharge Burnups by Path saved to {discharge_bu_plot}")

# --- Create keff plot ----

if CORE_KEFF:
    res_files = glob.glob(res_file_loc)

    # Sort res files by batch number
    def get_batch_number(filepath):
        match = re.search(r"Batch(\d+)", filepath)
        return int(match.group(1))

    res_files.sort(key=get_batch_number)

    # Only keep batches between MIN_BATCH and MAX_BATCH
    res_files = [
        filepath for filepath in res_files
        if MIN_BATCH <= get_batch_number(filepath) <= MAX_BATCH
    ]

    # Values to obtain
    keff_values = []
    keff_uncertainties = []
    days = []

    # Total elapsed time before current batch
    elapsed_days = 0.0

    # Search files for keff values
    for filepath in res_files:

        batch_keff_count = 0

        with open(filepath, "r") as f:

            for line in f:

                if line.strip().startswith("COL_KEFF"):

                    match = re.search(
                        r"COL_KEFF.*=\s*\[\s*([0-9.Ee+-]+)\s+([0-9.Ee+-]+)",
                        line
                    )

                    if match:
                        keff = float(match.group(1))
                        uncertainty = float(match.group(2))

                        keff_values.append(keff)
                        keff_uncertainties.append(uncertainty)

                        # Calculate day for this COL_KEFF
                        day = (
                            elapsed_days
                            + sum(BURNUP_STEPS[:batch_keff_count + 1])
                        )

                        days.append(day)

                        batch_keff_count += 1

        # Move to the starting day of the next batch
        elapsed_days += sum(BURNUP_STEPS)

    # Plot
    plt.figure(figsize=(10, 6))

    if KEFF_ERROR:
        plt.errorbar(
            days,
            keff_values,
            yerr=keff_uncertainties,
            marker="o",
            markersize=4,
            linestyle="-",
            capsize=3
        )
    else:
        plt.plot(
            days,
            keff_values,
            marker="o",
            markersize=4,
            linestyle="-"
        )

    plt.xlabel("Days")
    plt.ylabel("COL_KEFF")
    plt.ylim(1.0, 1.2)

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(core_keff_plot, dpi=300)
    plt.close()

    print(f"\nPlot saved as {core_keff_plot}")

