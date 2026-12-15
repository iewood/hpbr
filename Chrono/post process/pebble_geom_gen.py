# pebble_geom_gen.py
# Combines the zoned fuel pebbles (3_generate_serpent_zones.py) and the graphite corner
# pebbles (isolate_graphite.py) into the Serpent pebble-bed geometry file pebble_geom.inp.
# Paths and the Serpent frame come from pbr_common.py (same folder).
#
# Both inputs are in the cylinder frame (x along the axis, unshifted; y; z = UP). This
# script shifts both by the same amount, x = s - CYL_S_START, so x = 0 is the cylinder's
# upstream end face, matching the Serpent vessel (which starts at x = 0).

import os
import re
import glob
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from pbr_common import output_folder, CORE_R, CYL_S_START, PEBBLE_RADIUS

# ==========================================
# SETTINGS
# ==========================================
# Zone file from 3_generate_serpent_zones.py. None = newest pebble_subzones_step*.txt
SUBZONES_FILE = None
GRAPHITE_FILE = os.path.join(output_folder, "graphite_pebbles.txt")   # None = no graphite pebbles

PEBBLE_DIAMETER = 0.06   # m: graphite pebbles closer than this to a fuel pebble are removed
IMPUTE_RADIUS   = 0.10   # m: unassigned fuel pebbles take the majority zone of neighbors within this
UNIVERSE_ID     = 3      # value written in the 4th column of pebble_geom.inp

SHELL_THICKNESS = 0.06
CUT_Y_RANGE     = (0.0, 0.15)

output_inp  = os.path.join(output_folder, "pebble_geom.inp")
output_plot = os.path.join(output_folder, "combined_zoned_pebbles_3d_multi.png")

# ==========================================
# 1. LOAD ZONED FUEL PEBBLES
# ==========================================
if SUBZONES_FILE is None:
    cands = glob.glob(os.path.join(output_folder, "pebble_subzones_step*.txt"))
    if not cands:
        raise FileNotFoundError(f"No pebble_subzones_step*.txt in {output_folder}; run 3_generate_serpent_zones.py")
    SUBZONES_FILE = max(cands, key=os.path.getmtime)
print(f"Zone file: {SUBZONES_FILE}")

df_sub = pd.read_csv(SUBZONES_FILE, sep=r"\s+")
missing = {"x", "y", "z", "zone"} - set(df_sub.columns)
if missing:
    raise KeyError(f"Zone file is missing columns {missing}; rerun 3_generate_serpent_zones.py")
df_sub["zone"] = df_sub["zone"].replace(["unassigned", "nan", "None", ""], np.nan)

# Unassigned pebbles take the majority zone of their neighbors
unassigned = df_sub["zone"].isna()
print(f"Unassigned fuel pebbles: {int(unassigned.sum())} of {len(df_sub)}")
if unassigned.any() and (~unassigned).any():
    assigned = df_sub[~unassigned]
    tree = cKDTree(assigned[["x", "y", "z"]].values)
    zones_arr = assigned["zone"].values
    coords = df_sub.loc[unassigned, ["x", "y", "z"]].values
    imputed = []
    for c, nbrs in zip(coords, tree.query_ball_point(coords, r=IMPUTE_RADIUS)):
        if nbrs:
            vals, counts = np.unique(zones_arr[nbrs], return_counts=True)
            imputed.append(vals[np.argmax(counts)])
        else:
            imputed.append(zones_arr[tree.query(c)[1]])
    df_sub.loc[unassigned, "zone"] = imputed
    print("  Assigned them from neighboring pebbles.")

# ==========================================
# 2. LOAD GRAPHITE PEBBLES & REMOVE OVERLAPS
# ==========================================
dfs = [df_sub[["x", "y", "z", "zone"]]]
if GRAPHITE_FILE and os.path.exists(GRAPHITE_FILE):
    df_g = pd.read_csv(GRAPHITE_FILE, sep=r"\s+")[["x", "y", "z"]]
    df_g["zone"] = "graph_peb"
    # Fuel and graphite come from different runs, so some graphite pebbles overlap fuel
    # pebbles near the curved boundary: drop graphite pebbles closer than one diameter.
    d, _ = cKDTree(df_sub[["x", "y", "z"]].values).query(df_g[["x", "y", "z"]].values, k=1)
    keep = d >= PEBBLE_DIAMETER
    print(f"Graphite pebbles: {len(df_g)}; removed {int((~keep).sum())} overlapping fuel "
          f"(< {PEBBLE_DIAMETER} m); kept {int(keep.sum())}")
    dfs.append(df_g[keep])
else:
    print("No graphite file: writing fuel pebbles only.")

df = pd.concat(dfs, ignore_index=True)

# ==========================================
# 3. SERPENT FRAME & EXPORT
# ==========================================
if CYL_S_START is not None:
    x_shift = -CYL_S_START
    print(f"x = 0 at the cylinder end face (CYL_S_START = {CYL_S_START} m)")
else:
    x_shift = PEBBLE_RADIUS - df["x"].min()
    print("WARNING: CYL_S_START not set in pbr_common.py; estimating the end face from the "
          "upstream-most pebble. Set it from isolate_graphite.py's 'Mesh axial extent' for an exact match.")
df["x"] += x_shift
r = np.sqrt(df["y"]**2 + df["z"]**2)
print(f"Applied x shift {x_shift:+.4f} m")
print(f"Pebble centers: x {df.x.min():.4f}..{df.x.max():.4f} m, max radius {r.max():.4f} m (CORE_R = {CORE_R})")
tol = 0.005
if df.x.min() < PEBBLE_RADIUS - tol:
    print(f"WARNING: a pebble center is at x = {df.x.min():.4f} m, so it crosses the end face at x = 0. "
          "Check CYL_S_START.")
if r.max() > CORE_R - PEBBLE_RADIUS + tol:
    print(f"WARNING: a pebble center is at r = {r.max():.4f} m, so it crosses the wall (CORE_R = {CORE_R}). "
          "Check AXIS_POINT / CORE_R.")

with open(output_inp, "w") as f:
    for x, y, z, zone in zip(df["x"].values, df["y"].values, df["z"].values, df["zone"].values):
        f.write(f"{x:13.6e} {y:13.6e} {z:13.6e} {UNIVERSE_ID} {zone}\n")
print(f"Saved {len(df)} pebbles to: {output_inp}")

# ==========================================
# 4. 3D CHECK PLOTS (SERPENT FRAME)
# ==========================================
r_inner = CORE_R - SHELL_THICKNESS
masks = [
    (np.ones(len(df), dtype=bool), "Full Pebble Distribution"),
    (r >= r_inner, fr"Outer Shell ($r \geq {r_inner:.2f}$ m)"),
    ((df["y"] >= CUT_Y_RANGE[0]) & (df["y"] <= CUT_Y_RANGE[1]),
     fr"Internal View (${CUT_Y_RANGE[0]:g} \leq y \leq {CUT_Y_RANGE[1]:g}$ m)"),
]
fuel_zones = sorted(z for z in df["zone"].unique() if z != "graph_peb")
palette = np.array([
    [0.89, 0.10, 0.11, 1.0], [0.22, 0.49, 0.72, 1.0], [0.30, 0.69, 0.29, 1.0],
    [0.60, 0.31, 0.64, 1.0], [1.00, 0.50, 0.00, 1.0], [1.00, 1.00, 0.20, 1.0],
    [0.65, 0.34, 0.16, 1.0], [0.97, 0.51, 0.75, 1.0], [0.12, 0.69, 0.68, 1.0],
    [0.74, 0.74, 0.13, 1.0], [0.09, 0.75, 0.81, 1.0], [0.85, 0.54, 0.40, 1.0],
])
lims = [(df[c].min(), df[c].max()) for c in ("x", "y", "z")]

fig = plt.figure(figsize=(24, 8))
for k, (m, title) in enumerate(masks):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    sub = df[m]
    g = sub[sub["zone"] == "graph_peb"]
    if len(g):
        ax.scatter(g.x, g.y, g.z, c="black", s=10, alpha=0.85, edgecolors="none")
    for i, zn in enumerate(fuel_zones):
        zz = sub[sub["zone"] == zn]
        if len(zz):
            ax.scatter(zz.x, zz.y, zz.z, color=palette[i % len(palette)], s=10, alpha=0.85, edgecolors="none")
    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel("X, along axis (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
    ax.set_box_aspect([hi - lo for lo, hi in lims])
    ax.view_init(elev=5, azim=-85)
plt.tight_layout()
plt.savefig(output_plot, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {output_plot}")
