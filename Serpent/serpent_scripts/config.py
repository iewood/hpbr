"""
Shared settings for the Serpent PBR batch workflow.

Keep this file next to the other scripts. Python puts a script's own folder on
sys.path, so `python ../read_burnups.py 5` run from inside Batch5/ still finds it.
"""
import os
import re

# ==========================================
# SERPENT
# ==========================================
SERPENT_INPUT = "serpent.inp"
RES_FILE = SERPENT_INPUT + "_res.m"
BUMAT_RE = re.compile(re.escape(SERPENT_INPUT) + r"\.bumat(\d+)$")

# Depletion step lengths in days. MUST match the 'dep daystep' card in serpent.inp.
TIME_STEPS = [0.5, 1.5, 2.0, 6.0, 25.0, 45.0, 10.0, 5.0, 5.0, 2.5, 2.5]

# A batch is trimmed after the last step with COL_KEFF >= TARGET_KEFF
TARGET_KEFF = 1.00000

# Initial heavy-metal (U) mass per fuelled pebble, grams
INITIAL_U_MASS_GRAMS = 7.363

# ==========================================
# BATCH DIRECTORY LAYOUT (paths relative to a Batch directory)
# ==========================================
BATCH_DIR_PREFIX = "Batch"
BATCH_DIR_RE = re.compile(r"Batch(\d+)$")

INPUTS_DIR = "inputs"
DIST_DIR = os.path.join(INPUTS_DIR, "distributions")

PEBGEO_FILE = os.path.join(DIST_DIR, "pebble_geom.inp")
TRISO_TEMPLATE_FILE = os.path.join(DIST_DIR, "triso.inp")
TRISO_PARTICLES_FILE = os.path.join(INPUTS_DIR, "triso_particles.inp")
PEBBLE_PARTICLES_FILE = os.path.join(INPUTS_DIR, "pebble_particles.inp")
PARTICLE_UNIV_FILE = os.path.join(INPUTS_DIR, "particle_universes.inp")
FUEL_MATERIALS_FILE = os.path.join(INPUTS_DIR, "fuel_materials.inp")

POW_GLOB = "pebble_geom.inp_pow*.m"
POW_RE = re.compile(r"pebble_geom\.inp_pow(\d+)\.m$")

# Fuelled pebble universes are pebble<ZONE><lineage index>, e.g. pebbleA12.
# In batch b, universe pebbleXm sits at location m - b (Loc 1 = next to discharge).
FUEL_UNIVERSE_RE = re.compile(r"^pebble([A-Za-z]+)(\d+)$")


def batch_dir(root: str, batch_num: int) -> str:
    return os.path.join(root, f"{BATCH_DIR_PREFIX}{batch_num}")


def find_dist_dir(batch_path: str = ".") -> str:
    """Locates the distributions folder inside a batch directory."""
    for cand in (DIST_DIR, "distributions"):
        p = os.path.join(batch_path, cand)
        if os.path.isdir(p):
            return p
    return os.path.join(batch_path, DIST_DIR)


# ==========================================
# BURNUP UNITS
# ==========================================
BURNUP_UNIT = "GWd/MTU"


def burnup_gwd_per_mtu(power_w: float, days: float, mass_g: float = INITIAL_U_MASS_GRAMS) -> float:
    """P[W] * t[d] / m[g] is MWd/MTU; divide by 1000 for GWd/MTU."""
    return power_w * days / mass_g / 1000.0


def batch_header(batch_num: int) -> str:
    return f"Batch_{batch_num}_({BURNUP_UNIT})"


# ==========================================
# OUTPUT CSVs (written to the run root, i.e. the parent of the Batch directories)
# ==========================================
MEAN_CSV = "mean_burnups.csv"
MAX_CSV = "max_burnups.csv"                 # per universe: sum over steps of the zone's highest pebble power
MAX_DISCHARGE_CSV = "max_discharge_burnups.csv"  # per zone: MAX_CSV value of the universe at Loc 1
LOCATION_CSV = "burnups_by_location.csv"
DISCHARGE_CSV = "discharge_burnups.csv"
PEAKING_CSV = "power_peaking.csv"
DELTA_CSV = "discharge_burnup_change.csv"   # per batch: core-avg, largest discharge-zone and largest location changes
# Depletion step used to compare every zone-location between consecutive batches
# (burnup at the end of this step in batch N vs the same step in batch N-1)
COMPARE_STEP = 6
KEFF_CSV = "keff_summary.csv"               # per batch: BOC and EOC k_eff (after trimming)
ALL_CSVS = [MEAN_CSV, MAX_CSV, LOCATION_CSV, DISCHARGE_CSV, MAX_DISCHARGE_CSV, PEAKING_CSV, DELTA_CSV,
            KEFF_CSV]

# ==========================================
# PLOTTING
# ==========================================
# Pebble plots show the core in its real orientation: centred at the origin and tilted
# PLOT_TILT_DEG below horizontal (Serpent models it lying along x). Orientation is found
# from the data: the discharge end (Loc 1) goes to the lower right, and PLOT_TOP_ZONE
# (the outer top crown) goes on the upper side. plot_power.py has flags to flip either.
PLOT_TILT_DEG = 31.0
PLOT_TOP_ZONE = "F"

MIN_BATCH = 0
MAX_BATCH = 34
KEFF_ERROR = True

DISCHARGE_PLOT = "discharge_burnups.png"
MAX_DISCHARGE_PLOT = "max_discharge_burnups.png"
KEFF_PLOT = "COL_KEFF.png"
DELTA_PLOT = "discharge_burnup_change.png"

PLOT_RC = {
    "axes.labelsize": 18,
    "axes.titlesize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "figure.titlesize": 20,
}

ZONE_COLORS = {
    "A": "#1D4ED8",  # Royal Cobalt Blue (Inner Top)
    "B": "#F97316",  # Vibrant Tangerine (Inner Bottom)
    "C": "#0D9488",  # Deep Cyan-Teal (Mid Top)
    "D": "#7C3AED",  # Royal Violet (Mid Side)
    "E": "#22C55E",  # Emerald Green (Mid Bottom)
    "F": "#EAB308",  # Bright Amber-Yellow (Outer Top Crown)
    "G": "#DC2626",  # Crimson Red (Outer Upper Sides)
    "H": "#854D0E",  # Warm Espresso Brown (Outer Lower Sides)
    "I": "#DB2777",  # Vivid Cerise Magenta (Outer Bottom Crown)
}