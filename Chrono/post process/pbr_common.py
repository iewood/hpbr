# pbr_common.py
# Shared settings and helpers for the pebble-bed post-processing scripts:
#   1_process_kinematics.py, 2_visualize_residence.py, 3_generate_serpent_zones.py
# Keep this file in the same folder as the scripts. Geometry is defined ONCE here.

import os
import re
import glob
import numpy as np
import pandas as pd

# ==========================================
# PATHS & FILES
# ==========================================
input_folder  = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Dec26_Rounded/Output/cycle_core"
output_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Dec26_Rounded/post_process"
os.makedirs(output_folder, exist_ok=True)

FILE_PATTERN = r"step(\d+)\.csv"   # frame files, step number captured

ROW_START = 0          # first pebble row (0 = first data row after the header)
ROW_END   = None       # None = all rows in the file

EVENTS_CSV = os.path.join(output_folder, "pass_events.csv")
PEBBLE_CSV = os.path.join(output_folder, "pebble_summary.csv")
FRAMES_CSV = os.path.join(output_folder, "exits_per_frame.csv")
OPEN_CSV   = os.path.join(output_folder, "open_passes.csv")   # passes not finished by the end of the run

# ==========================================
# REACTOR GEOMETRY (ORIGINAL SIMULATION COORDINATES, m)
# ==========================================
# The core is a cylinder lying on a slope, tilted by THETA_DEG about y.
# Two directions in the x-z plane:
#   AXIS = (cos t, 0, -sin t)  along the cylinder axis, pointing downhill (toward +x)
#   UP   = (sin t, 0,  cos t)  perpendicular to the axis, pointing up through the top wall
THETA_DEG = 31.0
_t = np.radians(THETA_DEG)
AXIS = np.array([np.cos(_t), 0.0, -np.sin(_t)])
UP   = np.array([np.sin(_t), 0.0,  np.cos(_t)])

# Planes: a point (x, y, z) on the plane and the plane's normal vector.
# TOP and EXIT run parallel to the cylinder (normal = UP):
#   dropping below TOP = entering the core, dropping below EXIT = leaving the core.
# CROSS is the cross-section perpendicular to the cylinder axis (normal = AXIS), at the
#   middle of the cylinder; each pass records where it crosses this plane.
TOP_PLANE   = dict(point=(-1.33, 0.0, 1.69), normal=UP)
EXIT_PLANE  = dict(point=(0.42, 0.0, -1.16), normal=UP)
CROSS_PLANE = dict(point=(0.0, 0.0, 0.0),    normal=AXIS)

# Cylinder axis passes through AXIS_POINT along AXIS
AXIS_POINT = (0.0, 0.0, 0.0)
CORE_R     = 0.75

# Cylinder coordinates (relative to the axis):
#   s   = distance along AXIS (downhill positive)
#   y   = y offset from the axis
#   u   = distance along UP
#   r   = sqrt(y^2 + u^2)
#   phi = atan2(u, y): 0 deg = +y, 90 deg = up (top wall), 270 deg = bottom wall.
#         Same convention as the original scripts' cross-section.

# Serpent frame (applied by pebble_geom_gen.py to the zoned + graphite pebbles together).
# Must match the Serpent model, whose cylindrical vessel starts at x = 0:
#   x = s - CYL_S_START   (x = 0 at the cylinder's upstream end face)
#   y = y,  z = u         (cylinder axis along x, centered at y = z = 0)
# CYL_S_START = position of the upstream end face along AXIS, measured from AXIS_POINT (m,
# negative = upstream). isolate_graphite.py prints it from the interior OBJ ("Mesh axial
# extent"). None = estimate from the pebbles (upstream-most center - PEBBLE_RADIUS), with a warning.
CYL_S_START   = None
PEBBLE_RADIUS = 0.03

# ==========================================
# GEOMETRY HELPERS
# ==========================================
def _xyz(df):
    return df["x"].values, df["y"].values, df["z"].values


def height_above(df, plane):
    """Signed distance (m) from a plane along its normal."""
    n = np.asarray(plane["normal"], dtype=float)
    p0 = np.asarray(plane["point"], dtype=float)
    x, y, z = _xyz(df)
    return (x - p0[0]) * n[0] + (y - p0[1]) * n[1] + (z - p0[2]) * n[2]


def core_masks(df):
    """Return (h_top, h_exit, in_core_region, below_exit)."""
    h_top = height_above(df, TOP_PLANE)
    h_exit = height_above(df, EXIT_PLANE)
    return h_top, h_exit, (h_top <= 0) & (h_exit >= 0), h_exit < 0


def to_cyl_frame(df):
    """Return (s, y, u, r, phi) relative to the cylinder axis (see above)."""
    x, y, z = _xyz(df)
    dx, dy, dz = x - AXIS_POINT[0], y - AXIS_POINT[1], z - AXIS_POINT[2]
    s = dx * AXIS[0] + dz * AXIS[2]
    u = dx * UP[0] + dz * UP[2]
    r = np.sqrt(dy**2 + u**2)
    phi = np.mod(np.arctan2(u, dy), 2 * np.pi)
    return s, dy, u, r, phi


def plane_line_xz(plane, xlim, zlim, n=600):
    """Trace of a plane in the x-z side view, clipped to the box."""
    nx, _, nz = plane["normal"]
    px, _, pz = plane["point"]
    d = np.array([nz, -nx]) / np.hypot(nx, nz)            # direction along the plane in x-z
    L = 2 * (abs(xlim[1] - xlim[0]) + abs(zlim[1] - zlim[0]))
    tt = np.linspace(-L, L, n)
    xs, zs = px + tt * d[0], pz + tt * d[1]
    keep = (xs >= xlim[0]) & (xs <= xlim[1]) & (zs >= zlim[0]) & (zs <= zlim[1])
    return xs[keep], zs[keep]

# ==========================================
# I/O HELPERS
# ==========================================
try:
    import pyarrow.csv as pacsv
    HAVE_PYARROW = True
except ImportError:
    HAVE_PYARROW = False


def list_frames(start=0, end=None, folder=None, pattern=FILE_PATTERN):
    """Sorted list of (step, path) for available frame files."""
    folder = folder or input_folder
    rx = re.compile(pattern)
    frames = []
    for path in glob.glob(os.path.join(folder, "*.csv")):
        m = rx.fullmatch(os.path.basename(path))
        if m:
            step = int(m.group(1))
            if step >= start and (end is None or step <= end):
                frames.append((step, path))
    frames.sort()
    return frames


def read_frame(path):
    """Read x, y, z for the selected pebble rows (pyarrow if installed, else pandas)."""
    if HAVE_PYARROW:
        tbl = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(use_threads=False),
            convert_options=pacsv.ConvertOptions(include_columns=["x", "y", "z"]),
        )
        df = pd.DataFrame({c: tbl.column(c).to_numpy() for c in ("x", "y", "z")})
    else:
        df = pd.read_csv(path, usecols=["x", "y", "z"], engine="c")
    return df.iloc[ROW_START:ROW_END].reset_index(drop=True)


def nearest_frame(step, frames=None):
    """Return (step, path) of the available frame closest to `step`."""
    frames = frames or list_frames()
    steps = np.array([s for s, _ in frames])
    i = int(np.argmin(np.abs(steps - step)))
    return frames[i]


def load_passes(include_open=True):
    """Completed passes (pass_events.csv), plus passes still in progress at the end of the
    run (open_passes.csv, exit_step = NaN) if that file exists.
    Returns (passes, open_included)."""
    ev = pd.read_csv(EVENTS_CSV)
    if include_open and os.path.exists(OPEN_CSV):
        return pd.concat([ev, pd.read_csv(OPEN_CSV)], ignore_index=True), True
    return ev, False


def current_pass_at(step, passes, num_pebbles):
    """For every pebble, the pass it is on at `step` (entry <= step < exit).
    Original-core first passes (entry unknown) count as starting before step; open passes
    (exit_step NaN) count as running to the end. Returns a DataFrame indexed by pebble_id;
    pebbles in no listed pass get NaN."""
    ent, ext = passes["entry_step"], passes["exit_step"]
    m = (ent.isna() | (ent <= step)) & (ext.isna() | (ext > step))
    cur = passes.loc[m].drop_duplicates("pebble_id").set_index("pebble_id")
    return cur.reindex(np.arange(num_pebbles))
