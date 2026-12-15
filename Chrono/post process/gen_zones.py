# 3_generate_serpent_zones.py  (recycling version)
# Assigns, balances and visualizes Serpent sub-zones for one snapshot frame.
# Reads pass_events.csv from 1_process_kinematics.py plus ONE raw snapshot file.
# Geometry and paths come from pbr_common.py (same folder).
#
# Channel (path) of a pebble = where the pass it is on at the snapshot crossed CROSS_PLANE
#   (perpendicular to the cylinder axis). Angle phi = atan2(u, y): 0 deg = +y,
#   90 deg = top wall, 270 deg = bottom wall (same convention as the original scripts).
# Sub-zone count per channel scales with that channel's mean residence time (all
# completed passes). Within a channel, sub-zones are stacked along the cylinder axis,
# 1 = furthest downhill (largest s), as in the original script.

import os
import colorsys
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
import matplotlib.patheffects as pe

from pbr_common import (
    output_folder, EVENTS_CSV, PEBBLE_CSV, CORE_R,
    to_cyl_frame, list_frames, read_frame, nearest_frame, current_pass_at, load_passes,
)

plt.rcParams.update({
    'axes.labelsize': 18, 'axes.titlesize': 20,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'figure.titlesize': 20,
})

ZONE_COLORS = {
    'A': [0x1D/255, 0x4E/255, 0xD8/255, 1.0], 'B': [0xF9/255, 0x73/255, 0x16/255, 1.0],
    'C': [0x0D/255, 0x94/255, 0x88/255, 1.0], 'D': [0x7C/255, 0x3A/255, 0xED/255, 1.0],
    'E': [0x22/255, 0xC5/255, 0x5E/255, 1.0], 'F': [0xEA/255, 0xB3/255, 0x08/255, 1.0],
    'G': [0xDC/255, 0x26/255, 0x26/255, 1.0], 'H': [0x85/255, 0x4D/255, 0x0E/255, 1.0],
    'I': [0xDB/255, 0x27/255, 0x77/255, 1.0],
}

# ==========================================
# 1. SCRIPT SETTINGS
# ==========================================
MAKE_POLAR_ZONE_MAP           = True   # cross-sectional channel layout
MAKE_2D_SUBZONES_SIDE_BY_SIDE = True   # side views (outer shell vs internal cut), original coordinates

SAVE_DPI = 300
SAVE_FORMAT = "png"

# Snapshot step for zoning. A pebble in the zoned region QUALIFIES if the pass it is on at
# the snapshot crosses the cross-section after cycling starts and before the run ends.
#   - Original-core pebbles already past the cross-section at the start never get such a
#     crossing, so they disqualify a frame.
#   - Original-core pebbles that were upstream and crossed later (in the packed, cycling
#     core) DO qualify.
#   - Passes still in progress at the end count if they crossed (needs open_passes.csv,
#     written by 1_process_kinematics.py).
#   None   -> automatic: the qualifying frame closest to the middle of the run, i.e. every
#             zoned pebble qualifies. If none exists, the middle frame is used and reported.
#   number -> use the frame nearest that step (still checked, and the result reported).
SNAPSHOT_STEP = None
N_VERIFY = 20   # if the quick check finds no frame, read up to this many best candidates exactly

min_subzones = 8

# Zoned core = all pebbles within CORE_R of the cylinder axis. Optionally limit the
# length: (s_min, s_max) in m along the axis from AXIS_POINT (downhill positive). None = all.
ZONE_S_LIMITS = None

# Coordinates written to the Serpent file:
#   "axis"     -> x = along the cylinder axis, shifted so the core starts at x = 0.03;
#                 y, z = cross-section (z = UP), centered on the axis  [original script's convention]
#   "original" -> raw simulation x, y, z
SERPENT_FRAME = "axis"

SHELL_THICKNESS = 0.06
CUT_Y_RANGE     = (0.0, 0.15)

# ------------------------------------------
# CHANNEL LAYOUT  (r in m from the axis, deg = phi; 90 = top wall, 270 = bottom wall)
# ------------------------------------------
max_paths = 9
R_TICKS = [0.33, 0.63, CORE_R]

def assign_path_id(r, theta_rad):
    """Main path ID (1 to 9) from the crossing position."""
    deg = np.rad2deg(theta_rad) % 360.0
    if r <= 0.33:
        return 1 if 0 <= deg < 180 else 2
    if 200 < deg < 340:
        if r <= 0.66:
            return 5
        return 8 if (200 < deg < 240 or 300 < deg < 340) else 9
    if r <= 0.63:
        return 3 if 20 < deg < 160 else 4
    return 6 if 60 < deg < 120 else 7

assign_path_vec = np.vectorize(assign_path_id, otypes=[int])

def make_subzone_color(parent_rgba, use_alternate):
    hue, lightness, saturation = colorsys.rgb_to_hls(*parent_rgba[:3])
    l_odd = min(0.44, max(0.30, lightness))
    if not use_alternate:
        return list(colorsys.hls_to_rgb(hue, l_odd, saturation)) + [1.0]
    l_even = min(0.74, l_odd + 0.26)
    return list(colorsys.hls_to_rgb(hue, l_even, min(1.0, saturation * 1.12))) + [1.0]

# ==========================================
# 2. LOAD PASSES & ASSIGN PATHS PER PASS
# ==========================================
print("Loading pass events and assigning channels...")
events, open_included = load_passes()   # completed passes + passes open at the end of the run
if not open_included:
    print("NOTE: open_passes.csv not found - rerun 1_process_kinematics.py (full scan) to save it.\n"
          "      Until then, pebbles whose pass was unfinished at the end of the run count as not qualifying.")
has_cross = events['cross_y'].notna()
events['path_id'] = 0
events.loc[has_cross, 'path_id'] = assign_path_vec(
    events.loc[has_cross, 'cross_r'].values,
    np.radians(events.loc[has_cross, 'cross_phi_deg'].values),
)

done = events['residence_time'].notna() & (events['path_id'] > 0)
avg_res_time_per_path = events[done].groupby('path_id')['residence_time'].mean() \
                                    .reindex(range(1, max_paths + 1))
n_pass_per_path = events[done].groupby('path_id').size().reindex(range(1, max_paths + 1), fill_value=0)
min_avg_res_time = np.nanmin(avg_res_time_per_path.values) if avg_res_time_per_path.notna().any() else 1.0

num_subzones_per_path = {
    p: (max(1, int(round(avg_res_time_per_path[p] / min_avg_res_time * min_subzones)))
        if not np.isnan(avg_res_time_per_path[p]) else 1)
    for p in range(1, max_paths + 1)
}

# ==========================================
# 3. CHOOSE & LOAD SNAPSHOT
# ==========================================
frames = list_frames()
frame_steps = np.array([st for st, _ in frames])
frame_paths = dict(frames)
mid_step = (frame_steps[0] + frame_steps[-1]) / 2
pebbles = pd.read_csv(PEBBLE_CSV)

s_lo, s_hi = ZONE_S_LIMITS if ZONE_S_LIMITS is not None else (-np.inf, np.inf)
print(f"Zoned region: r <= {CORE_R} m from the cylinder axis"
      + (f", s = {s_lo} to {s_hi} m" if ZONE_S_LIMITS is not None else " (full length)"))


def load_snapshot(step):
    """Read a frame; return (df, zone_mask, cur) with each pebble's current pass attached.
    df['ok'] = the current pass crossed the cross-section (after cycling started)."""
    df = read_frame(frame_paths[step])
    s_ax, yy, u, r, _ = to_cyl_frame(df)
    df['s'], df['ys'], df['u'], df['r'] = s_ax, yy, u, r
    cur = current_pass_at(step, events, len(df))
    df['path_id'] = cur['path_id'].fillna(0).astype(int).values
    df['ok'] = cur['cross_y'].notna().values
    zone = ((df['s'] >= s_lo) & (df['s'] <= s_hi) & (df['r'] <= CORE_R)).values
    return df, zone, cur


def quick_bad_counts():
    """Per frame, the number of pebbles in the core (between the top and exit planes) whose
    current pass never crosses the cross-section, from the CSVs alone (no frames read).
    This counts the whole core, so it is an upper bound for the zoned region."""
    first = frame_steps[0]
    no_cross = events['cross_y'].isna()
    a = [events.loc[no_cross, 'entry_step'].fillna(first).values]
    b = [events.loc[no_cross, 'exit_step'].fillna(np.inf).values]
    if not open_included:
        # Unfinished passes unknown: treat them as not qualifying from (about) their last exit on
        open_ids = pebbles.loc[pebbles['in_core_at_end'].astype(bool), 'pebble_id']
        done_ev = events[events['exit_step'].notna()]
        last_exit = done_ev.groupby('pebble_id')['exit_step'].max()
        open_start = last_exit.reindex(open_ids).fillna(first).values
        a.append(open_start)
        b.append(np.full(open_start.size, np.inf))
    ia = np.searchsorted(frame_steps, np.concatenate(a), 'left')
    ib = np.searchsorted(frame_steps, np.concatenate(b), 'left')
    diff = np.zeros(len(frame_steps) + 1, dtype=int)
    np.add.at(diff, ia, 1)
    np.add.at(diff, ib, -1)
    return np.cumsum(diff)[:-1]


def n_bad(df, zone):
    return int((zone & ~df['ok'].values).sum())


snap_note = ""
if SNAPSHOT_STEP is not None:
    snap_step = nearest_frame(SNAPSHOT_STEP, frames)[0]
    df_snap, zone, cur = load_snapshot(snap_step)
    snap_note = "user-chosen step"
else:
    bad = quick_bad_counts()
    good = np.flatnonzero(bad == 0)
    snap_step = None
    if good.size:
        print(f"Quick check: {good.size} qualifying frames "
              f"(step {frame_steps[good[0]]} to {frame_steps[good[-1]]})")
        best = good[np.argmin(np.abs(frame_steps[good] - mid_step))]
        snap_step = int(frame_steps[best])
        df_snap, zone, cur = load_snapshot(snap_step)
        snap_note = "every zoned pebble qualifies (closest qualifying frame to mid-run)"
    else:
        # The quick check counts the whole core; check the most promising frames exactly
        order = np.lexsort((np.abs(frame_steps - mid_step), bad))[:N_VERIFY]
        print(f"Quick check: no frame qualifies (fewest non-qualifying pebbles in core: {bad.min()}). "
              f"Checking the {len(order)} best candidates exactly...")
        for k in order:
            df_k, zone_k, cur_k = load_snapshot(int(frame_steps[k]))
            if n_bad(df_k, zone_k) == 0:
                snap_step, df_snap, zone, cur = int(frame_steps[k]), df_k, zone_k, cur_k
                snap_note = "every zoned pebble qualifies (exact check)"
                break
    if snap_step is None:
        snap_step = nearest_frame(mid_step, frames)[0]
        df_snap, zone, cur = load_snapshot(snap_step)
        snap_note = "NO QUALIFYING FRAME EXISTS - using the middle frame"

num_pebbles = len(df_snap)
nb = n_bad(df_snap, zone)
orig = (cur['started_in_core'] == True).values
crossed = df_snap['ok'].values
listed = cur['pass_number'].notna().values
n_orig_ok = int((zone & orig & crossed).sum())
n_orig_past = int((zone & orig & ~crossed).sum())
n_new_nocross = int((zone & ~orig & listed & ~crossed).sum())
n_unknown = int((zone & ~listed).sum())
print(f"\nSnapshot step {snap_step}: {snap_note}")
print(f"  Pebbles in zoned region: {int(zone.sum())}; qualifying: {int(zone.sum()) - nb}; not qualifying: {nb}")
print(f"    original-core, already past the cross-section at the start: {n_orig_past}")
print(f"    recycled, did not reach the cross-section before the run ended: {n_new_nocross}")
if n_unknown:
    print(f"    pass unfinished at end of run, not saved (rerun script 1): {n_unknown}")
print(f"  Original-core pebbles included (crossed after cycling started): {n_orig_ok}")
if snap_note.startswith("NO QUALIFYING"):
    print("  WARNING: no frame has every zoned pebble crossing the cross-section after cycling "
          "starts and before the run ends. Non-qualifying pebbles are left unassigned.")

df_core = df_snap[zone].copy()
core_paths = df_core['path_id'].values
n_unassigned = int((core_paths == 0).sum())
print(f"  Without a channel (unassigned): {n_unassigned}")

# ==========================================
# 4. ALLOCATE SUBZONES & PRINT STATS
# ==========================================
subzone_ids = np.zeros(len(df_core), dtype=int)
subzone_labels = {0: "unassigned"}
global_sz_counter = 1

print("\n--- Path Sub-Zone Division Summary ---")
print(f"{'Path':<6} | {'Avg Res Time':>14} | {'Passes':>8} | {'Sub-Zones':>10} | {'Core Pebbles':>12}")
print("-" * 64)

for p in range(1, max_paths + 1):
    path_mask = (core_paths == p)
    n_pebbles = int(path_mask.sum())
    if n_pebbles == 0:
        continue
    k_p = num_subzones_per_path[p]
    base_per_zone, remainder = divmod(n_pebbles, k_p)
    zone_counts = [base_per_zone] * k_p
    for r_idx in range(k_p - remainder, k_p):
        zone_counts[r_idx] += 1

    # Stack sub-zones along the cylinder axis: 1 = furthest downhill (largest s)
    order = np.argsort(-df_core['s'].values[path_mask])
    sorted_idx = np.flatnonzero(path_mask)[order]

    zone_letter = chr(64 + p)
    start = 0
    for z_idx, count in enumerate(zone_counts):
        if count == 0:
            continue
        subzone_ids[sorted_idx[start:start + count]] = global_sz_counter
        subzone_labels[global_sz_counter] = f"pebble{zone_letter}{z_idx + 1}"
        global_sz_counter += 1
        start += count

    res_val = f"{avg_res_time_per_path[p]:.1f}" if not np.isnan(avg_res_time_per_path[p]) else "N/A"
    print(f"{p:<6} | {res_val:>14} | {n_pass_per_path[p]:>8} | {k_p:>10} | {n_pebbles:>12}")

# Export TXT file
df_core['zone'] = [subzone_labels.get(sid, "unassigned") for sid in subzone_ids]
if SERPENT_FRAME == "axis":
    out = pd.DataFrame({'x': df_core['s'] - df_core['s'].min() + 0.03, 'y': df_core['ys'],
                        'z': df_core['u'], 'zone': df_core['zone']})
else:
    out = df_core[['x', 'y', 'z', 'zone']]
txt_path = os.path.join(output_folder, f"pebble_subzones_step{snap_step}.txt")
out.to_csv(txt_path, sep=" ", index=False)
print(f"\nSaved {len(out)} zoned pebbles ({SERPENT_FRAME} coordinates) to: {txt_path}")

# ==========================================
# 5. PLOTS
# ==========================================
zone_palette = [ZONE_COLORS[chr(65 + i)] for i in range(max_paths)]
cmap_zones = ListedColormap(zone_palette)
norm_zones = BoundaryNorm(np.arange(0.5, max_paths + 1.5, 1.0), cmap_zones.N)

if MAKE_POLAR_ZONE_MAP:
    fig_polar, ax_polar = plt.subplots(figsize=(10, 8.5), subplot_kw={'projection': 'polar'})
    Rg, Tg = np.meshgrid(np.linspace(0, CORE_R, 500), np.linspace(0, 2 * np.pi, 500))
    Z_grid = assign_path_vec(Rg, Tg)

    mesh = ax_polar.pcolormesh(Tg, Rg, Z_grid, cmap=cmap_zones, norm=norm_zones, shading='auto', zorder=1)
    ax_polar.contour(Tg, Rg, Z_grid, levels=np.arange(1.5, max_paths + 0.5, 1.0),
                     colors='black', linewidths=1.5, zorder=2)
    ax_polar.grid(True, color='white', linestyle='--', linewidth=1.2, alpha=0.85, zorder=2)
    ax_polar.set_ylim(0, CORE_R)
    ax_polar.set_yticks(R_TICKS)
    ax_polar.set_yticklabels([])
    ax_polar.tick_params(axis='x', labelsize=16, pad=8)
    for r_val in R_TICKS:
        t_label = ax_polar.text(np.radians(22.5), r_val, f"{r_val:.2f} m", color='white',
                                fontweight='bold', fontsize=13, ha='left', va='center', zorder=20)
        t_label.set_path_effects([pe.withStroke(linewidth=3.2, foreground='black')])

    ax_polar.set_title("Cross-Sectional Zone Mapping (looking down the axis)",
                       fontsize=20, fontweight='bold', pad=25)
    cbar = plt.colorbar(mesh, ax=ax_polar, shrink=0.82, pad=0.08, ticks=np.arange(1, max_paths + 1))
    cbar.set_ticklabels([f"Channel {chr(65 + i)}" for i in range(max_paths)])
    cbar.ax.tick_params(labelsize=16)

    out_path = os.path.join(output_folder, f"polar_plot_zoning.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_polar)
    print(f"Saved: {out_path}")

if MAKE_2D_SUBZONES_SIDE_BY_SIDE:
    colors_array = np.zeros((global_sz_counter, 4))
    colors_array[0] = [0.58, 0.58, 0.58, 0.0]   # unassigned: transparent
    for sid in range(1, global_sz_counter):
        label = subzone_labels[sid]
        colors_array[sid] = make_subzone_color(ZONE_COLORS[label[6]], int(label[7:]) % 2 == 0)
    cmap_subzones = ListedColormap(colors_array)

    pad = 0.08
    xlim = (df_core['x'].min() - pad, df_core['x'].max() + pad)
    zlim = (df_core['z'].min() - pad, df_core['z'].max() + pad)

    def format_slice(ax, title, show_y):
        ax.set_title(title, fontsize=15, fontweight='bold', pad=8)
        ax.set_xlabel("X (m)", fontsize=18, labelpad=10)
        if show_y:
            ax.set_ylabel("Z (m)", fontsize=18, labelpad=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*zlim)
        ax.set_aspect('equal', adjustable='box')
        ax.set_facecolor("#F7F8FA")
        ax.grid(True, linestyle='--', alpha=0.45, color='#CCCCCC', zorder=0)

    r_inner = CORE_R - SHELL_THICKNESS
    shell_m = ((df_core['r'] >= r_inner) & (df_core['ys'] > 0) & (df_core['path_id'] > 0)).values
    cut_m = ((df_core['ys'] >= CUT_Y_RANGE[0]) & (df_core['ys'] <= CUT_Y_RANGE[1]) & (df_core['path_id'] > 0)).values
    shell_o = np.argsort(df_core['y'].values[shell_m])
    cut_o = np.argsort(-df_core['y'].values[cut_m])

    fig_sub, (ax_shell, ax_cut) = plt.subplots(1, 2, figsize=(15, 7), sharey=True, constrained_layout=True)
    fig_sub.suptitle(f"Sub-Zone Assignment (Step {snap_step})", fontsize=20, fontweight='bold')

    ax_shell.scatter(df_core['x'].values[shell_m][shell_o], df_core['z'].values[shell_m][shell_o],
                     c=subzone_ids[shell_m][shell_o], cmap=cmap_subzones, vmin=0, vmax=global_sz_counter - 1, s=34, zorder=2)
    format_slice(ax_shell, fr"Outer Shell ($r \geq {r_inner:.2f}$ m, $y > 0$)", True)

    ax_cut.scatter(df_core['x'].values[cut_m][cut_o], df_core['z'].values[cut_m][cut_o],
                   c=subzone_ids[cut_m][cut_o], cmap=cmap_subzones, vmin=0, vmax=global_sz_counter - 1, s=20, zorder=2)
    format_slice(ax_cut, fr"Internal View (${CUT_Y_RANGE[0]:g} \leq y \leq {CUT_Y_RANGE[1]:g}$ m)", False)

    hndl, lbl = [], []
    for zl in sorted({subzone_labels[sid][6] for sid in range(1, global_sz_counter)}):
        d_d = Line2D([0], [0], marker='o', ls='None', mfc=make_subzone_color(ZONE_COLORS[zl], False), mec='black', mew=0.4, ms=11)
        d_l = Line2D([0], [0], marker='o', ls='None', mfc=make_subzone_color(ZONE_COLORS[zl], True), mec='black', mew=0.4, ms=11)
        hndl.append((d_d, d_l))
        lbl.append(zl)
    fig_sub.legend(handles=hndl, labels=lbl, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
                   title="Channel", loc='center left', bbox_to_anchor=(1.01, 0.50),
                   fontsize=16, title_fontsize=17, frameon=True, framealpha=0.95)

    out_path = os.path.join(output_folder, f"spectral_subzones_step{snap_step}.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_sub)
    print(f"Saved: {out_path}")

print("\nScript 3 Complete.")