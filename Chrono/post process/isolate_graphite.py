# isolate_graphite.py
# Finds the graphite "corner" pebbles: pebbles from a filled STRAIGHT-cylinder run that lie
# outside the CURVED (rounded-corner) core. These fill the corners in the Serpent model.
#
# Inputs:
#   STRAIGHT_FILL_FILE : one frame from a Chrono run of the straight-cylinder version of the
#                        CAD (same radius, length and position), filled with pebbles
#   INTERIOR_OBJ       : the curved core's interior as a solid (the "mold" of the inside),
#                        in the SAME coordinates as the simulation
# Geometry (planes, axis, radius) comes from pbr_common.py (same folder).
#
# Output (in output_folder):
#   graphite_pebbles.txt              x y z in the cylinder frame (x along the axis,
#                                     unshifted; y; z = UP), same frame as the zone file
#   pebble_mesh_classification.png    check plot (original coordinates)

import os
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import trimesh

from pbr_common import (
    output_folder, CORE_R, TOP_PLANE, EXIT_PLANE, CROSS_PLANE, AXIS, AXIS_POINT,
    CYL_S_START, PEBBLE_RADIUS, core_masks, to_cyl_frame, plane_line_xz,
)

# ==========================================
# SETTINGS
# ==========================================
STRAIGHT_FILL_FILE = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Dec26_Straight/Output/fill/step000102.csv"
INTERIOR_OBJ       = "/projects/uwhtgr/HPBR/chrono_work/Isabella/data/attempt2_interior.obj"

CHUNK_SIZE = 10000      # pebbles per inside/outside batch (limits memory use on the HPC)

SAVE_DPI = 300
SAVE_FORMAT = "png"

graphite_txt = os.path.join(output_folder, "graphite_pebbles.txt")

# ==========================================
# 1. LOAD PEBBLES & KEEP THE CYLINDER
# ==========================================
df = pd.read_csv(STRAIGHT_FILL_FILE, usecols=["x", "y", "z"])
print(f"Pebbles loaded: {len(df)}")

# Keep pebbles inside the cylinder: between the top and exit planes (drops the inlet and
# outlet) and within CORE_R of the axis
_, _, in_region, _ = core_masks(df)
s_ax, yy, u, r, _ = to_cyl_frame(df)
keep = in_region & (r <= CORE_R)
df = df[keep].copy()
df["s"], df["yc"], df["u"] = s_ax[keep], yy[keep], u[keep]
print(f"Pebbles in the cylinder: {len(df)}")

# ==========================================
# 2. LOAD MESH (ORIGINAL COORDINATES, NO ROTATION)
# ==========================================
mesh = trimesh.load(INTERIOR_OBJ, force="mesh")
print("Mesh loaded. Checking watertightness...")
if not mesh.is_watertight:
    print("Mesh is not watertight. Attempting to repair...")
    mesh.process()
    mesh.fix_normals()
    if not mesh.is_watertight:
        mesh.fill_holes()
    print("Success: mesh is watertight." if mesh.is_watertight
          else "WARNING: mesh is still not watertight; inside/outside tests may be wrong.")
else:
    print("Mesh is watertight.")

lo, hi = mesh.bounds
print(f"Mesh bounds:    x {lo[0]:+.3f}..{hi[0]:+.3f}  y {lo[1]:+.3f}..{hi[1]:+.3f}  z {lo[2]:+.3f}..{hi[2]:+.3f}")
print(f"Pebble bounds:  x {df.x.min():+.3f}..{df.x.max():+.3f}  y {df.y.min():+.3f}..{df.y.max():+.3f}  "
      f"z {df.z.min():+.3f}..{df.z.max():+.3f}")

# Axial extent of the vessel from the mesh: its upstream end face sets CYL_S_START
s_mesh = (mesh.vertices - np.asarray(AXIS_POINT)) @ AXIS
print(f"Mesh axial extent (along AXIS from AXIS_POINT): {s_mesh.min():+.4f} to {s_mesh.max():+.4f} m "
      f"(length {s_mesh.max() - s_mesh.min():.4f} m)")
print(f"  -> set CYL_S_START = {s_mesh.min():.4f} in pbr_common.py (upstream end face = Serpent x = 0)")
print(f"  Straight-fill check: upstream-most pebble center at s = {df['s'].min():+.4f} m "
      f"(expect about CYL_S_START + {PEBBLE_RADIUS})")
if CYL_S_START is not None and abs(CYL_S_START - s_mesh.min()) > 0.005:
    print(f"WARNING: CYL_S_START = {CYL_S_START} differs from the mesh end face by "
          f"{CYL_S_START - s_mesh.min():+.4f} m")

# ==========================================
# 3. INSIDE / OUTSIDE THE CURVED CORE
# ==========================================
pts = df[["x", "y", "z"]].to_numpy()
inside = np.zeros(len(pts), dtype=bool)
for i in range(0, len(pts), CHUNK_SIZE):
    print(f"  Processing {i} to {min(i + CHUNK_SIZE, len(pts))} of {len(pts)}...")
    inside[i:i + CHUNK_SIZE] = mesh.contains(pts[i:i + CHUNK_SIZE])

inside_pebbles = df[inside]
corner_pebbles = df[~inside]
print(f"Inside the curved core: {len(inside_pebbles)}")
print(f"Corner (graphite) pebbles: {len(corner_pebbles)}")
if len(corner_pebbles) > 0.5 * len(df):
    print("WARNING: more than half the pebbles are outside the mesh. Check that the OBJ is in "
          "the simulation's coordinates and units (m).")

# ==========================================
# 4. EXPORT (CYLINDER FRAME, SAME AS THE ZONE FILE)
# ==========================================
pd.DataFrame({"x": corner_pebbles["s"], "y": corner_pebbles["yc"], "z": corner_pebbles["u"]}) \
  .to_csv(graphite_txt, sep=" ", index=False)
print(f"Saved {len(corner_pebbles)} graphite pebbles to: {graphite_txt}")

# ==========================================
# 5. CHECK PLOT (ORIGINAL COORDINATES)
# ==========================================
fig, ax = plt.subplots(figsize=(11, 8))
ax.scatter(inside_pebbles["x"], inside_pebbles["z"], s=2, alpha=0.4, c="pink", label="Inside (fuel)")
ax.scatter(corner_pebbles["x"], corner_pebbles["z"], s=2, alpha=0.6, c="dimgray", label="Corner (graphite)")
pad = 0.1
xl = (df.x.min() - pad, df.x.max() + pad)
zl = (df.z.min() - pad, df.z.max() + pad)
for plane, style in ((TOP_PLANE, "k--"), (CROSS_PLANE, "k:"), (EXIT_PLANE, "k--")):
    xs, zs = plane_line_xz(plane, xl, zl)
    ax.plot(xs, zs, style, lw=1.2)
ax.set_xlim(*xl)
ax.set_ylim(*zl)
ax.set_aspect("equal", adjustable="box")
ax.grid(True, linestyle="--", alpha=0.45, color="#BBBBBB")
ax.set_xlabel("X (m)")
ax.set_ylabel("Z (m)")
ax.set_title(f"Straight-cylinder fill: {len(inside_pebbles)} inside, {len(corner_pebbles)} graphite")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=5)
save_path = os.path.join(output_folder, f"pebble_mesh_classification.{SAVE_FORMAT}")
plt.savefig(save_path, dpi=SAVE_DPI, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {save_path}")
