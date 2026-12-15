"""
3D scatter of fuelled-pebble power from one pow file, with the core in its real orientation:
centred at the origin and tilted PLOT_TILT_DEG (config.py) below horizontal.

    python plot_power.py Batch34/inputs/distributions/pebble_geom.inp_pow5.m [-o pebble_power_3D.png]

Options:
    --flip-axial   swap which end of the core goes to the lower right
    --flip-up      swap which radial side goes on top
    --no-tilt      plot Serpent's coordinates unchanged (centred only)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import config as cfg
from pow_utils import fuel_mask, read_pow_file


def orient_core(xyz_cm, universes, tilt_deg, top_zone, flip_axial=False, flip_up=False, no_tilt=False):
    """
    Serpent coordinates (core axis along x) -> plot coordinates in metres:
    centred on the pebble bed, axis tilted `tilt_deg` below horizontal, discharge end (Loc 1)
    at the lower right, `top_zone` on the upper side.
    """
    xyz = xyz_cm / 100.0
    centre = (xyz.min(axis=0) + xyz.max(axis=0)) / 2.0
    c = xyz - centre
    if no_tilt:
        return c

    # Axial direction: discharge (lowest lineage index per zone = Loc 1) goes to the lower right
    lo, hi = [], []
    by_zone = {}
    for i, u in enumerate(universes):
        m = cfg.FUEL_UNIVERSE_RE.match(u)
        if m:
            by_zone.setdefault(m.group(1), []).append((int(m.group(2)), i))
    for items in by_zone.values():
        idx = np.array(items)
        lo.extend(idx[idx[:, 0] == idx[:, 0].min(), 1])
        hi.extend(idx[idx[:, 0] == idx[:, 0].max(), 1])
    s = 1.0
    if lo and hi and c[lo, 0].mean() < c[hi, 0].mean():
        s = -1.0
    if flip_axial:
        s = -s

    # "Up" radial direction: the side (y or z) where the top zone sits
    up_axis, t = 2, 1.0
    top = [i for z, items in by_zone.items() if z == top_zone for _, i in items]
    if top:
        off = c[top, 1:].mean(axis=0)              # (y, z) offset of the top zone
        up_axis = 1 + int(np.argmax(np.abs(off)))  # 1 = y, 2 = z
        t = 1.0 if off[up_axis - 1] >= 0 else -1.0
    else:
        print(f"[WARNING] zone {top_zone} not found; assuming Serpent +z is up.")
    if flip_up:
        t = -t
    side_axis = 3 - up_axis

    a, r = s * c[:, 0], t * c[:, up_axis]
    th = np.radians(tilt_deg)
    x = a * np.cos(th) + r * np.sin(th)
    z = -a * np.sin(th) + r * np.cos(th)
    y = s * t * c[:, side_axis]                    # keeps the transform a rotation (no mirror)
    print(f"Orientation: discharge end at Serpent {'+' if s > 0 else '-'}x, "
          f"zone {top_zone} up along Serpent {'+' if t > 0 else '-'}{'yz'[up_axis - 1]}, "
          f"tilt {tilt_deg} deg")
    return np.column_stack([x, y, z])


ap = argparse.ArgumentParser()
ap.add_argument("pow_file")
ap.add_argument("-o", "--output", default="pebble_power_3D.png")
ap.add_argument("--flip-axial", action="store_true")
ap.add_argument("--flip-up", action="store_true")
ap.add_argument("--no-tilt", action="store_true")
args = ap.parse_args()

plt.rcParams.update(cfg.PLOT_RC)

xyz, uni, pw = read_pow_file(args.pow_file)
xyz_m = orient_core(xyz, uni, cfg.PLOT_TILT_DEG, cfg.PLOT_TOP_ZONE,
                    args.flip_axial, args.flip_up, args.no_tilt)  # all pebbles, so centring uses the whole bed
mask = fuel_mask(uni, pw)
xyz_m = xyz_m[mask]
p_kw = pw[mask] / 1000.0    # W -> kW

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection="3d")
sc = ax.scatter(xyz_m[:, 0], xyz_m[:, 1], xyz_m[:, 2], c=p_kw, cmap="viridis",
                s=15, alpha=0.9, edgecolors="none")

ax.set_title("3D Pebble Power Distribution (Fueled Only)", pad=20)
ax.set_xlabel("X (m)", labelpad=30)
ax.set_ylabel("Y (m)", labelpad=18)
ax.set_zlabel("Z (m)", labelpad=15)
ax.xaxis.set_major_locator(MaxNLocator(5))
ax.yaxis.set_major_locator(MaxNLocator(3))
ax.tick_params(axis="y", pad=6)

dims = xyz_m.max(axis=0) - xyz_m.min(axis=0)
if (dims > 0).all():
    ax.set_box_aspect(dims, zoom=0.85)  # zoom < 1 leaves room for the axis labels

cbar = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.15)
cbar.set_label("Pebble Power (kW)", rotation=270, labelpad=25)

# 3D axis labels sit outside the axes box, which bbox_inches="tight" can miss; pad generously
plt.savefig(args.output, dpi=300, bbox_inches="tight", pad_inches=0.6)
print(f"Plot saved as {args.output}")