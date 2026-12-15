# 3_generate_serpent_zones.py
# Instantly merges master kinematics with a chosen snapshot frame to assign, 
# balance, and visualize Serpent subzones.

import os
import colorsys
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
import matplotlib.patheffects as pe

# ==========================================
# GLOBAL SETTINGS & COLORS
# ==========================================
plt.rcParams.update({
    'axes.labelsize': 18,
    'axes.titlesize': 20,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'figure.titlesize': 20,
})

ZONE_COLORS = {
    'A': [0x1D/255, 0x4E/255, 0xD8/255, 1.0], 'B': [0xF9/255, 0x73/255, 0x16/255, 1.0],
    'C': [0x0D/255, 0x94/255, 0x88/255, 1.0], 'D': [0x7C/255, 0x3A/255, 0xED/255, 1.0],
    'E': [0x22/255, 0xC5/255, 0x5E/255, 1.0], 'F': [0xEA/255, 0xB3/255, 0x08/255, 1.0],
    'G': [0xDC/255, 0x26/255, 0x26/255, 1.0], 'H': [0x85/255, 0x4D/255, 0x0E/255, 1.0],
    'I': [0xDB/255, 0x27/255, 0x77/255, 1.0],
}

# ==========================================
# 1. PARAMETERS & SETUP
# ==========================================
input_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/july_rounded/DEMO_OUTPUT/Emptying"
output_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Post_Processing/workflow_test"
os.makedirs(output_folder, exist_ok=True)

# ------------------------------------------
# PLOT SELECTION SWITCHES
# ------------------------------------------
MAKE_POLAR_ZONE_MAP           = True   # 2D cross-sectional polar zone layout
MAKE_2D_SUBZONES_SIDE_BY_SIDE = True   # Flat 2D side-by-side sub-zones (Outer Shell vs Internal Cut)

SAVE_DPI = 300
SAVE_FORMAT = "png"
snapshot_frame = 12000
row_start, num_pebbles = 0, 155115

theta_deg = 31.0
z_top = -0.45
z_min = -2.15
CORE_R = 0.75
vessel_top = -0.5025
vessel_bot = -1.9425

min_subzones = 8

# ==========================================
# FUNCTIONS
# ==========================================
def assign_path_id(r, theta_rad):
    """Assigns main path ID (1 to 9) based on active cross-sectional geometry."""
    deg = np.rad2deg(theta_rad) % 360.0
    
    if r <= 0.33: 
        return 1 if 0 <= deg < 180 else 2
    else:
        if 200 < deg < 340:
            if r <= 0.66: 
                return 5
            else: 
                return 8 if (200 < deg < 240 or 300 < deg < 340) else 9
        else:
            if r <= 0.63: 
                return 3 if 20 < deg < 160 else 4
            else: 
                return 6 if 60 < deg < 120 else 7

def make_subzone_color(parent_rgba, use_alternate):
    hue, lightness, saturation = colorsys.rgb_to_hls(*parent_rgba[:3])
    if not use_alternate:
        l_odd = min(0.44, max(0.30, lightness))
        return list(colorsys.hls_to_rgb(hue, l_odd, saturation)) + [1.0]
    l_odd = min(0.44, max(0.30, lightness))
    l_even = min(0.74, l_odd + 0.26)
    return list(colorsys.hls_to_rgb(hue, l_even, min(1.0, saturation * 1.12))) + [1.0]

# ==========================================
# 2. LOAD MASTER & ASSIGN PATHS
# ==========================================
print("Loading master kinematics and assigning path IDs...")
df_master = pd.read_csv(os.path.join(output_folder, "master_kinematics.csv"))

path_ids = np.zeros(num_pebbles, dtype=int)
valid_cross = df_master['cross_y'].notna()

# Fixed physical center of the cylindrical core barrel
y_c = 0.0
z_c = (vessel_top + vessel_bot) / 2.0  # -1.2225 m

y_cross = df_master.loc[valid_cross, 'cross_y'].values
z_cross = df_master.loc[valid_cross, 'cross_z'].values

r_cross = np.sqrt((y_cross - y_c)**2 + (z_cross - z_c)**2)
theta_cross = np.mod(np.arctan2(z_cross - z_c, y_cross - y_c), 2 * np.pi)

cross_idx = np.where(valid_cross)[0]
for idx, r_i, t_i in zip(cross_idx, r_cross, theta_cross):
    path_ids[idx] = assign_path_id(r_i, t_i)

# Dynamic sub-zone calculation
max_paths = 9
avg_res_time_per_path = {}
for p in range(1, max_paths + 1):
    mask = (path_ids == p) & df_master['residence_time'].notna()
    avg_res_time_per_path[p] = df_master.loc[mask, 'residence_time'].mean() if np.any(mask) else np.nan

valid_res_times = [t for t in avg_res_time_per_path.values() if not np.isnan(t)]
min_avg_res_time = min(valid_res_times) if valid_res_times else 1.0

num_subzones_per_path = {}
for p in range(1, max_paths + 1):
    if not np.isnan(avg_res_time_per_path[p]):
        num_subzones_per_path[p] = max(1, int(round((avg_res_time_per_path[p] / min_avg_res_time) * min_subzones)))
    else:
        num_subzones_per_path[p] = 1

# ==========================================
# 3. LOAD SNAPSHOT & APPLY GEOMETRY
# ==========================================
print(f"Applying spatial transforms and zoning for snapshot {snapshot_frame}...")
df_snap = pd.read_csv(os.path.join(input_folder, f'step{snapshot_frame:06d}.csv'), skiprows=range(1, row_start + 1), nrows=num_pebbles, usecols=["x", "y", "z"])

theta_rad = np.radians(-theta_deg)
df_snap['x_rot'] = df_snap['x'] * np.cos(theta_rad) + df_snap['z'] * np.sin(theta_rad)
df_snap['z_plot'] = -df_snap['x'] * np.sin(theta_rad) + df_snap['z'] * np.cos(theta_rad)
df_snap['y_plot'] = df_snap['y']

in_vessel = (df_snap['z_plot'] >= z_min) & (df_snap['z_plot'] <= z_top)
x_center = df_snap.loc[in_vessel, 'x_rot'].mean() if np.any(in_vessel) else 0.0
df_snap['x_plot'] = df_snap['x_rot'] - x_center

df_core = df_snap[(df_snap['z_plot'] >= vessel_bot) & (df_snap['z_plot'] <= vessel_top)].copy()

# Shifts for Serpent alignment
df_core['z_plot'] += -((df_core['z_plot'].min() + df_core['z_plot'].max()) / 2.0)
df_core = df_core[np.sqrt(df_core['y_plot']**2 + df_core['z_plot']**2) <= CORE_R].copy()
df_core['x_plot'] += (0.03 - df_core['x_plot'].min())

# ==========================================
# 4. ALLOCATE SUBZONES & PRINT STATS
# ==========================================
core_paths = path_ids[df_core.index]
subzone_ids = np.zeros(len(df_core), dtype=int)
subzone_labels = {0: "unassigned"}
global_sz_counter = 1

print("\n--- Path Sub-Zone Division Summary ---")
print(f"{'Path':<6} | {'Avg Res Time':<14} | {'Sub-Zones':<10} | {'Core Pebbles':<12}")
print("-" * 55)

for p in range(1, max_paths + 1):
    path_mask = (core_paths == p)
    n_pebbles = np.sum(path_mask)
    if n_pebbles == 0: continue
        
    k_p = num_subzones_per_path[p]
    base_per_zone, remainder = divmod(n_pebbles, k_p)
    
    zone_counts = [base_per_zone] * k_p
    for r_idx in range(k_p - remainder, k_p): zone_counts[r_idx] += 1
        
    valid_order = np.argsort(-df_core.loc[path_mask, 'x_plot'].values)
    sorted_idx = np.where(path_mask)[0][valid_order]
    
    zone_letter = chr(64 + p)
    start_idx = 0
    for z_idx, count in enumerate(zone_counts):
        if count == 0: continue
        subzone_ids[sorted_idx[start_idx : start_idx + count]] = global_sz_counter
        subzone_labels[global_sz_counter] = f"pebble{zone_letter}{z_idx + 1}"
        global_sz_counter += 1
        start_idx += count

    res_val = f"{avg_res_time_per_path[p]:.1f}" if not np.isnan(avg_res_time_per_path[p]) else "N/A"
    print(f"{p:<6} | {res_val:>14} | {k_p:>10} | {n_pebbles:>12}")

# Export TXT file
df_core['zone'] = [subzone_labels.get(sid, "unassigned") for sid in subzone_ids]
txt_path = os.path.join(output_folder, f"pebble_subzones_frame{snapshot_frame}.txt")
df_core[['x_plot', 'y_plot', 'z_plot', 'zone']].to_csv(txt_path, sep=" ", index=False)
print(f"\nSaved {len(df_core)} zoned pebbles to: {txt_path}")

# ==========================================
# 5. GENERATE PLOTS
# ==========================================
if MAKE_POLAR_ZONE_MAP or MAKE_2D_SUBZONES_SIDE_BY_SIDE:
    zone_palette = [ZONE_COLORS[chr(65 + i)] for i in range(max_paths)]
    cmap_zones = ListedColormap(zone_palette)
    norm_zones = matplotlib.colors.BoundaryNorm(np.arange(0.5, max_paths + 1.5, 1.0), cmap_zones.N)

# ------------------------------------------
# PLOT 1: 2D POLAR ZONE MAP (CLEAN RADIAL LABELS ON TOP OF CONTOURS)
# ------------------------------------------
if MAKE_POLAR_ZONE_MAP:
    fig_polar, ax_polar = plt.subplots(figsize=(10, 8.5), subplot_kw={'projection': 'polar'})
    
    r_v = np.linspace(0, CORE_R, 500)
    t_v = np.linspace(0, 2 * np.pi, 500)
    R, T = np.meshgrid(r_v, t_v)
    Z_grid = np.vectorize(assign_path_id)(R, T)

    # Shaded zones
    mesh = ax_polar.pcolormesh(
        T, R, Z_grid,
        cmap=cmap_zones, norm=norm_zones,
        shading='auto', zorder=1
    )

    # Black zone boundary lines
    ax_polar.contour(
        T, R, Z_grid,
        levels=np.arange(1.5, max_paths + 0.5, 1.0),
        colors='black', linewidths=1.5, zorder=2
    )

    # White dashed grid lines
    ax_polar.grid(True, color='white', linestyle='--', linewidth=1.2, alpha=0.85, zorder=2)
    ax_polar.set_ylim(0, CORE_R)

    # Set radial tick positions, suppress default labels
    r_ticks = [0.33, 0.63, 0.75]
    ax_polar.set_yticks(r_ticks)
    ax_polar.set_yticklabels([])
    ax_polar.tick_params(axis='x', labelsize=16, pad=8)

    # Draw radial labels at 22.5 deg with zorder=20 so they sit cleanly on top
    for r_val in r_ticks:
        t_label = ax_polar.text(
            np.radians(22.5), r_val, f"{r_val:.2f} m",
            color='white', fontweight='bold', fontsize=13,
            ha='left', va='center', zorder=20
        )
        t_label.set_path_effects([pe.withStroke(linewidth=3.2, foreground='black')])

    ax_polar.set_title("Cross-Sectional Zone Mapping", fontsize=20, fontweight='bold', pad=25)
    
    cbar = plt.colorbar(mesh, ax=ax_polar, shrink=0.82, pad=0.08, ticks=np.arange(1, max_paths + 1))
    cbar.set_ticklabels([f"Channel {chr(65 + i)}" for i in range(max_paths)])
    cbar.ax.tick_params(labelsize=16)

    out_path_polar = os.path.join(output_folder, f"polar_plot_zoning.{SAVE_FORMAT}")
    plt.savefig(out_path_polar, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_polar)
    print(f"Generated 2D Polar Zone map: {out_path_polar}")

# ------------------------------------------
# PLOT 2: 2D SUB-ZONES SIDE-BY-SIDE (SIMPLIFIED LEGEND)
# ------------------------------------------
if MAKE_2D_SUBZONES_SIDE_BY_SIDE:
    colors_array = np.zeros((global_sz_counter, 4))
    colors_array[0] = [0.58, 0.58, 0.58, 0.0]
    for sid in range(1, global_sz_counter):
        label = subzone_labels[sid]
        colors_array[sid] = make_subzone_color(ZONE_COLORS[label[6]], int(label[7:]) % 2 == 0)
    cmap_subzones = ListedColormap(colors_array)

    def format_slice(ax, title, show_y):
        ax.set_title(title, fontsize=18, fontweight='bold', pad=10)
        ax.set_xlabel("Straightened X (m)", fontsize=18, labelpad=10)
        if show_y: ax.set_ylabel("Straightened Z (m)", fontsize=18, labelpad=10)
        ax.set_xlim(df_core['x_plot'].min() - 0.08, df_core['x_plot'].max() + 0.08)
        ax.set_ylim(df_core['z_plot'].min() - 0.08, df_core['z_plot'].max() + 0.08)
        ax.set_aspect('equal', adjustable='box')
        ax.set_facecolor("#F7F8FA")
        ax.grid(True, linestyle='--', alpha=0.45, color='#CCCCCC', zorder=0)

    r_cyl = np.sqrt(df_core['y_plot']**2 + df_core['z_plot']**2)
    shell_m = (r_cyl >= (CORE_R - 0.06)) & (df_core['y_plot'] > 0) & (core_paths > 0)
    cut_m = (df_core['y_plot'] >= 0) & (df_core['y_plot'] <= 0.15) & (core_paths > 0)

    shell_o = np.argsort(df_core.loc[shell_m, 'y_plot'].values)
    cut_o = np.argsort(-df_core.loc[cut_m, 'y_plot'].values)

    fig_sub, (ax_shell, ax_cut) = plt.subplots(1, 2, figsize=(20, 6.5), sharey=True, constrained_layout=True)
    fig_sub.suptitle(f"Spectral Sub-Zone Assignment (Snapshot Frame {snapshot_frame})", fontsize=20, fontweight='bold')

    ax_shell.scatter(df_core.loc[shell_m, 'x_plot'].values[shell_o], df_core.loc[shell_m, 'z_plot'].values[shell_o],
                     c=subzone_ids[shell_m][shell_o], cmap=cmap_subzones, vmin=0, vmax=global_sz_counter - 1, s=34, zorder=2)
    format_slice(ax_shell, f"Sub-zones – Outer Shell ($r \geq {CORE_R - 0.06:.2f}$ m, $y > 0$)", True)

    ax_cut.scatter(df_core.loc[cut_m, 'x_plot'].values[cut_o], df_core.loc[cut_m, 'z_plot'].values[cut_o],
                   c=subzone_ids[cut_m][cut_o], cmap=cmap_subzones, vmin=0, vmax=global_sz_counter - 1, s=20, zorder=2)
    format_slice(ax_cut, r"Sub-zones – Internal View ($0 \leq y \leq 0.15$ m)", False)

    # Simplified Legend: Title 'Channel', labeled with single letters A-I
    hndl, lbl = [], []
    for zl in sorted({subzone_labels[s][6] for s in range(1, global_sz_counter)}):
        cd = make_subzone_color(ZONE_COLORS[zl], False)
        cl = make_subzone_color(ZONE_COLORS[zl], True)
        d_d = Line2D([0], [0], marker='o', ls='None', mfc=cd, mec='black', mew=0.4, ms=11)
        d_l = Line2D([0], [0], marker='o', ls='None', mfc=cl, mec='black', mew=0.4, ms=11)
        hndl.append((d_d, d_l))
        lbl.append(zl)

    fig_sub.legend(
        handles=hndl,
        labels=lbl,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
        title="Channel",
        loc='center left',
        bbox_to_anchor=(1.01, 0.50),
        fontsize=16,
        title_fontsize=17,
        frameon=True,
        framealpha=0.95
    )

    out_path_sub = os.path.join(output_folder, f"spectral_subzones.{SAVE_FORMAT}")
    plt.savefig(out_path_sub, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_sub)
    print(f"Generated Sub-Zone plot: {out_path_sub}")

print("\nScript 3 Complete.")