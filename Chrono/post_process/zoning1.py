# zones pebbles based on scheme provided for the midway point
# also counts residence time to provide data, this does not impact zoning
# creates plots and generates pebble subzone text file for use in Serpent geometry generation

import os
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for HPC

from scipy.spatial import cKDTree
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ==========================================
# 1. PARAMETERS & SETUP
# ==========================================
input_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/july_rounded/DEMO_OUTPUT/Emptying"
output_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Post_Processing/July_Rounded"
os.makedirs(output_folder, exist_ok=True)

SAVE_DPI = 300
SAVE_FORMAT = "png"

# Pebble row parameters
row_start = 0
row_end = 155115
num_pebbles = row_end - row_start

# Frame parameters
start_step = 0
end_step = 25000    
snapshot_frame = 12000 # Snapshot frame for spatial plotting
dt = 10

# Tilted Reactor Geometry (Used for entry/exit tracking)
theta_deg = 31.0
z_top = -0.45 
z_min = -2.15  

# Snapshot Zoning Boundaries (Used exclusively for sub-zone assignment)
vessel_top = -0.5025
vessel_bot = -1.9425

# Zoning parameters
ZONING_VERSION = 3  
min_subzones = 8 # number of subzones in the fastest path

def get_rotated_coords(x, z, theta=31.0):
    theta_rad = np.radians(-theta)
    x_rot = x * np.cos(theta_rad) + z * np.sin(theta_rad)
    z_rot = -x * np.sin(theta_rad) + z * np.cos(theta_rad)
    return x_rot, z_rot

def transform_to_centered_straight_coords(df, theta=31.0, z_t=-0.45, z_m=-2.4):
    theta_rad = np.radians(-theta)
    x_rot = df['x'].values * np.cos(theta_rad) + df['z'].values * np.sin(theta_rad)
    z_rot = -df['x'].values * np.sin(theta_rad) + df['z'].values * np.cos(theta_rad)
    
    in_vessel_mask = (z_rot >= z_m) & (z_rot <= z_t)
    x_center = x_rot[in_vessel_mask].mean() if np.any(in_vessel_mask) else 0.0
        
    df['x_plot'] = x_rot - x_center
    df['y_plot'] = df['y']
    df['z_plot'] = z_rot
    return df

def assign_path_id(r, theta_rad, version):
    """Assigns main path ID (1 to N) based on cross-sectional geometry."""
    deg = np.rad2deg(theta_rad) % 360.0
    if version == 1:
        if r <= 0.15: return 1
        elif r <= 0.39: return 2 if 0 <= deg < 180 else 3
        elif r <= 0.57: return 5 if 200 <= deg < 340 else 4
        elif r <= 0.66:
            if (0 <= deg < 60) or (120 <= deg < 180): return 7
            elif 60 <= deg < 120: return 6
            elif 220 <= deg < 320: return 9
            else: return 8
        else:
            if 60 <= deg < 120: return 10
            elif (200 <= deg < 240) or (300 <= deg < 340): return 12
            elif 240 <= deg < 300: return 13
            else: return 11

    if version == 2:
        if r <= 0.33: return 1 if 0 <= deg < 180 else 2
        elif r <= 0.66:
            if 20 <= deg < 160: return 3
            elif 200 <= deg < 340: return 5
            else: return 4
        else:
            if 60 <= deg < 120: return 6
            elif (200 <= deg < 240) or (300 <= deg < 340): return 8
            elif 240 <= deg < 300: return 9
            else: return 7

    if version == 3:
        if r <= 0.33: return 1 if 0 <= deg < 180 else 2
        else:
            if 200 < deg < 340:
                if r <= 0.66: return 5
                else: return 8 if (200 < deg < 240 or 300 < deg < 340) else 9
            else:
                if r <= 0.63: return 3 if 20 < deg < 160 else 4
                else: return 6 if 60 < deg < 120 else 7

# ==========================================
# 2. SCAN ALL FRAMES (EVENT & PATH TRACKING)
# ==========================================
entry_steps = np.full(num_pebbles, np.nan)
exit_steps = np.full(num_pebbles, np.nan)
started_in_core = np.zeros(num_pebbles, dtype=bool)
path_ids = np.zeros(num_pebbles, dtype=int)  # Path 0 = Unassigned / Grey

print(f"Scanning frames {start_step} to {end_step} for entry/exit events and X>=0 crossings...")

for step in range(start_step, end_step + dt, dt):
    filepath = os.path.join(input_folder, f'step{step:06d}.csv')
    if not os.path.exists(filepath):
        continue

    df = pd.read_csv(
        filepath, skiprows=range(1, row_start+1), nrows=num_pebbles, usecols=["x", "y", "z"]
    )

    x_rot, z_rot = get_rotated_coords(df['x'].values, df['z'].values, theta=theta_deg)
    in_vessel_mask = (z_rot >= z_min) & (z_rot <= z_top)

    if step == start_step:
        started_in_core = in_vessel_mask.copy()

    # Track Entry (passes z_top)
    entered_mask = (z_rot <= z_top) & np.isnan(entry_steps) & ~started_in_core
    entry_steps[entered_mask] = step

    # Track Exit (passes z_min AFTER passing z_top)
    exited_mask = (z_rot < z_min) & np.isnan(exit_steps) & ~np.isnan(entry_steps)
    exit_steps[exited_mask] = step

    x_center = x_rot[in_vessel_mask].mean() if np.any(in_vessel_mask) else 0.0
    x_plot = x_rot - x_center

    # Path Assignment: ALL pebbles that pass x>=0 inside the vessel
    cross_mask = in_vessel_mask & (x_plot >= 0) & (path_ids == 0)
    
    if np.any(cross_mask):
        y_cross = df['y'].values[cross_mask]
        z_cross = z_rot[cross_mask]
        
        y_c = (y_cross.max() + y_cross.min()) / 2.0 if len(y_cross) > 1 else y_cross[0]
        z_c = (z_cross.max() + z_cross.min()) / 2.0 if len(z_cross) > 1 else z_cross[0]
        
        r = np.sqrt((y_cross - y_c)**2 + (z_cross - z_c)**2)
        theta_rad = np.mod(np.arctan2(z_cross - z_c, y_cross - y_c), 2 * np.pi)
        
        cross_indices = np.where(cross_mask)[0]
        for idx, r_i, t_i in zip(cross_indices, r, theta_rad):
            path_ids[idx] = assign_path_id(r_i, t_i, ZONING_VERSION)

# Total residence times across fully transited pebbles
total_residence_times = exit_steps - entry_steps

# ==========================================
# 3. DYNAMIC SUB-ZONE CALCULATION
# ==========================================
max_paths = 13 if ZONING_VERSION == 1 else 9
avg_res_time_per_path = {}

for p in range(1, max_paths + 1):
    mask = (path_ids == p) & ~np.isnan(total_residence_times)
    if np.any(mask):
        avg_res_time_per_path[p] = np.nanmean(total_residence_times[mask])
    else:
        avg_res_time_per_path[p] = np.nan

# Find minimum average total residence time among active paths
valid_res_times = [t for t in avg_res_time_per_path.values() if not np.isnan(t)]
min_avg_res_time = min(valid_res_times) if len(valid_res_times) > 0 else 1.0

# Calculate number of sub-zones per path: k_p = round((T_p / T_min) * 4)
num_subzones_per_path = {}
for p in range(1, max_paths + 1):
    if not np.isnan(avg_res_time_per_path[p]):
        ratio = avg_res_time_per_path[p] / min_avg_res_time
        num_subzones_per_path[p] = max(1, int(round(ratio * min_subzones)))
    else:
        num_subzones_per_path[p] = 1

# ==========================================
# 4. SNAPSHOT PROCESSING & SUB-ZONE ASSIGNMENT
# ==========================================
print(f"\nProcessing 3D snapshot for frame {snapshot_frame}...")
snap_path = os.path.join(input_folder, f'step{snapshot_frame:06d}.csv')

if not os.path.exists(snap_path):
    raise FileNotFoundError(f"Snapshot file step{snapshot_frame:06d}.csv not found.")

df_snap = pd.read_csv(
    snap_path, skiprows=range(1, row_start+1), nrows=num_pebbles, usecols=["x", "y", "z"]
)

# Apply coordinate transformation centered on the full core geometry (z_top to z_min)
df_snap = transform_to_centered_straight_coords(df_snap, theta=theta_deg, z_t=z_top, z_m=z_min)

# STRICT ZONING MASK: Only include pebbles between vessel_top and vessel_bot for sub-zone assignment
zoning_mask = (df_snap['z_plot'] >= vessel_bot) & (df_snap['z_plot'] <= vessel_top)
df_snap_core = df_snap[zoning_mask].copy()

# --------------------------------------------------------------------------
# SHIFT X_PLOT: Ensure the pebble with the minimum x_plot is located at x = 0.03
# --------------------------------------------------------------------------
min_x_val = df_snap_core['x_plot'].min()
x_shift = 0.03 - min_x_val
df_snap_core['x_plot'] += x_shift
print(f"Shifted x_plot by {x_shift:+.5f} m (lowest x_plot is now {df_snap_core['x_plot'].min():.4f} m)")

# --------------------------------------------------------------------------
# SHIFT Z_PLOT: Center the pebbles about z = 0
# --------------------------------------------------------------------------
min_z = df_snap_core['z_plot'].min()
max_z = df_snap_core['z_plot'].max()
mid_z = (min_z + max_z) / 2.0
z_shift = -mid_z
df_snap_core['z_plot'] += z_shift
print(f"Shifted z_plot by {z_shift:+.5f} m (center is now {(df_snap_core['z_plot'].min() + df_snap_core['z_plot'].max()) / 2.0:.5f} m)")

# Pull path IDs only for the tightly bounded snapshot pebbles
core_paths = path_ids[zoning_mask]
core_indices = np.arange(len(df_snap_core))

# Initialize array for unique global sub-zone IDs
subzone_ids = np.zeros(len(df_snap_core), dtype=int)
subzone_labels = {0: "unassigned"}
global_subzone_counter = 1

print("\n--- Path Sub-Zone Division Summary ---")
print(f"{'Path':<6} | {'Avg Res Time':<14} | {'Sub-Zones':<10} | {'Core Pebbles':<12} | {'Base per Zone':<14} | {'Remainder'}")
print("-" * 75)

for p in range(1, max_paths + 1):
    path_mask = (core_paths == p)
    path_pebble_indices = core_indices[path_mask]
    n_pebbles_in_path = len(path_pebble_indices)
    
    if n_pebbles_in_path == 0:
        continue
        
    k_p = num_subzones_per_path[p]
    base_per_zone = int(round(n_pebbles_in_path / k_p))
    total_alloc = base_per_zone * k_p
    remainder = n_pebbles_in_path - total_alloc
    
    # Generate list of pebble counts per sub-zone (with tail-adjusted remainders)
    zone_counts = [base_per_zone] * k_p
    if remainder > 0:
        for r_idx in range(k_p - remainder, k_p):
            zone_counts[r_idx] += 1
    elif remainder < 0:
        for r_idx in range(k_p - abs(remainder), k_p):
            zone_counts[r_idx] -= 1

    # --- MODIFIED: Sort pebbles in Path p by x_plot (descending) ---
    # This ensures subzone 1 gets the pebbles with the most positive x
    p_x_vals = df_snap_core['x_plot'].values[path_mask]
    valid_x_order = np.argsort(-p_x_vals) # Negative sign forces descending order
    sorted_pebble_indices = path_pebble_indices[valid_x_order]
    
    # --- MODIFIED: Map path ID to uppercase letter (1 -> 'A', 2 -> 'B', etc.) ---
    zone_letter = chr(64 + p)
    
    # Slice and assign sub-zone IDs
    start_idx = 0
    for z_idx, count in enumerate(zone_counts):
        if count <= 0:
            continue
        end_idx = start_idx + count
        assigned_indices = sorted_pebble_indices[start_idx:end_idx]
        
        # --- MODIFIED: Create label format like pebbleA1, pebbleA2 ---
        label_str = f"pebble{zone_letter}{z_idx + 1}"
        
        subzone_ids[assigned_indices] = global_subzone_counter
        subzone_labels[global_subzone_counter] = label_str
        
        global_subzone_counter += 1
        start_idx = end_idx

    res_val_str = f"{avg_res_time_per_path[p]:.1f}" if not np.isnan(avg_res_time_per_path[p]) else "N/A"
    print(f"{p:<6} | {res_val_str:>14} | {k_p:>10} | {n_pebbles_in_path:>12} | {base_per_zone:>14} | {remainder:>9}")

# ==========================================
# EXPORT ZONED PEBBLES TO TEXT FILE
# ==========================================
print("\nExporting zoned pebble coordinates and sub-zone labels...")

# Map each numeric subzone ID to its string representation (e.g., 'pebbleA1', 'pebbleB2', etc.)
df_snap_core['zone'] = [subzone_labels.get(sid, "unassigned") for sid in subzone_ids]

# Export coordinates (x_plot, y_plot, z_plot) and zone label space-delimited
txt_output_path = os.path.join(output_folder, f"pebble_subzones_frame{snapshot_frame}.txt")
df_snap_core[['x_plot', 'y_plot', 'z_plot', 'zone']].to_csv(
    txt_output_path, sep=" ", index=False
)
print(f"Successfully saved {len(df_snap_core)} zoned pebbles to: {txt_output_path}")

# ==========================================
# 5. GENERATE PLOTS (MAIN ZONES & SUB-ZONES)
# ==========================================
x_min, x_max = df_snap_core['x_plot'].min(), df_snap_core['x_plot'].max()
y_min, y_max = df_snap_core['y_plot'].min(), df_snap_core['y_plot'].max()
z_min_c, z_max_c = df_snap_core['z_plot'].min(), df_snap_core['z_plot'].max()
x_dim, y_dim, z_dim = x_max - x_min, y_max - y_min, z_max_c - z_min_c

# Radial depth mapping
r_inner_threshold = 0.75 - (1 * 0.06)
near_x0_mask = df_snap_core['x_plot'].abs() < 0.15
z_max_near_x0 = df_snap_core.loc[near_x0_mask, 'z_plot'].max() if np.any(near_x0_mask) else df_snap_core['z_plot'].max()
y_center, z_center = 0.0, z_max_near_x0 - 0.72
r_cyl = np.sqrt((df_snap_core['y_plot'] - y_center)**2 + (df_snap_core['z_plot'] - z_center)**2)

# Subplot masks
shell_mask = (r_cyl >= r_inner_threshold)
cut_mask = (df_snap_core['y_plot'] >= 0) & (df_snap_core['y_plot'] <= 0.15)

def format_3d_axes(ax, title):
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Straightened X (m)", labelpad=15)
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.set_zlabel("Straightened Z (m)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min_c, z_max_c)
    ax.set_box_aspect([x_dim, y_dim, z_dim])
    ax.view_init(elev=5, azim=-85)

# --------------------------------------------------------------------------
# PLOT 1: MAIN ZONES 3D SCATTER (WITHOUT SUBZONES, ZONE A - I)
# --------------------------------------------------------------------------
main_zone_palette = np.array([
    [0.70, 0.70, 0.70, 0.3], # 0 = Grey
    [0.12, 0.47, 0.71, 1.0], # A
    [0.68, 0.78, 0.91, 1.0], # B
    [1.00, 0.50, 0.05, 1.0], # C
    [1.00, 0.73, 0.47, 1.0], # D
    [0.17, 0.63, 0.17, 1.0], # E
    [0.60, 0.85, 0.56, 1.0], # F
    [0.84, 0.15, 0.16, 1.0], # G
    [1.00, 0.60, 0.60, 1.0], # H
    [0.58, 0.40, 0.74, 1.0], # I
])
cmap_main = ListedColormap(main_zone_palette[:max_paths + 1])
norm_main = matplotlib.colors.BoundaryNorm(np.arange(-0.5, max_paths + 1.5, 1.0), cmap_main.N)

fig_main = plt.figure(figsize=(18, 8))

ax_shell_m = fig_main.add_subplot(121, projection='3d')
ax_shell_m.scatter(
    df_snap_core.loc[shell_mask, 'x_plot'],
    df_snap_core.loc[shell_mask, 'y_plot'],
    df_snap_core.loc[shell_mask, 'z_plot'],
    c=core_paths[shell_mask], cmap=cmap_main, norm=norm_main,
    s=8, alpha=0.9, edgecolors='none'
)
format_3d_axes(ax_shell_m, fr"Assigned Zones - Outer Shell ($r \geq {r_inner_threshold:.2f}$m)")

ax_cut_m = fig_main.add_subplot(122, projection='3d')
sc_cut = ax_cut_m.scatter(
    df_snap_core.loc[cut_mask, 'x_plot'],
    df_snap_core.loc[cut_mask, 'y_plot'],
    df_snap_core.loc[cut_mask, 'z_plot'],
    c=core_paths[cut_mask], cmap=cmap_main, norm=norm_main,
    s=8, alpha=0.9, edgecolors='none'
)
format_3d_axes(ax_cut_m, r"Assigned Zones - Internal View ($0 \leq y \leq 0.15$)")

cbar_m = fig_main.colorbar(sc_cut, ax=[ax_shell_m, ax_cut_m], pad=0.03, shrink=0.75)
cbar_m.set_ticks(np.arange(0, max_paths + 1))
cbar_m.set_ticklabels(["Grey (Unassigned)"] + [f"Zone {chr(65 + i)}" for i in range(max_paths)])

out_path_main = os.path.join(output_folder, f"spectral_zones_plot.{SAVE_FORMAT}")
plt.savefig(out_path_main, dpi=SAVE_DPI, bbox_inches='tight')
plt.close(fig_main)
print(f"Generated 3D Main Zones plot: {out_path_main}")

# --------------------------------------------------------------------------
# PLOT 2: 2D POLAR ZONE MAP (VERSION 3 BOUNDARIES WITH LETTERS)
# --------------------------------------------------------------------------
fig_polar = plt.figure(figsize=(10, 8))
ax_polar = fig_polar.add_subplot(111, projection='polar')

r_vals = np.linspace(0, 0.75, 400)
theta_vals = np.linspace(0, 2 * np.pi, 400)
R, THETA = np.meshgrid(r_vals, theta_vals)

Z_grid = np.zeros_like(R, dtype=int)
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        Z_grid[i, j] = assign_path_id(R[i, j], THETA[i, j], ZONING_VERSION)

mesh = ax_polar.pcolormesh(THETA, R, Z_grid, cmap=cmap_main, norm=norm_main, shading='auto')
ax_polar.set_title(f"Cross-Sectional Zone Mapping (Version {ZONING_VERSION})", fontsize=16, pad=25)

# (Boundary ring plotting loop removed from here)

cbar_p = fig_polar.colorbar(mesh, ax=ax_polar, pad=0.1)
cbar_p.set_ticks(np.arange(0, max_paths + 1))
cbar_p.set_ticklabels(["Grey (Excluded)"] + [f"Zone {chr(65 + i)}" for i in range(max_paths)])

out_path_polar = os.path.join(output_folder, f"polar_plot_zoning_v{ZONING_VERSION}.{SAVE_FORMAT}")
plt.savefig(out_path_polar, dpi=SAVE_DPI, bbox_inches='tight')
plt.close(fig_polar)
print(f"Generated 2D Polar Zone map: {out_path_polar}")

# --------------------------------------------------------------------------
# PLOT 3: SUB-ZONES 3D SCATTER (PEBBLE A1, A2, B1...)
# --------------------------------------------------------------------------
base_palette = np.array([
    [0.89, 0.10, 0.11, 1.0], [0.22, 0.49, 0.72, 1.0], [0.30, 0.69, 0.29, 1.0],
    [0.60, 0.31, 0.64, 1.0], [1.00, 0.50, 0.00, 1.0], [1.00, 1.00, 0.20, 1.0],
    [0.65, 0.34, 0.16, 1.0], [0.97, 0.51, 0.75, 1.0], [0.12, 0.69, 0.68, 1.0],
    [0.74, 0.74, 0.13, 1.0], [0.09, 0.75, 0.81, 1.0], [0.85, 0.54, 0.40, 1.0]
])

num_total_subzones = global_subzone_counter
colors_array = np.zeros((num_total_subzones, 4))
colors_array[0] = [0.7, 0.7, 0.7, 0.3]

for sub_id in range(1, num_total_subzones):
    colors_array[sub_id] = base_palette[(sub_id - 1) % len(base_palette)]

cmap_subzones = ListedColormap(colors_array)

fig_sub = plt.figure(figsize=(18, 8))

ax_shell = fig_sub.add_subplot(121, projection='3d')
ax_shell.scatter(
    df_snap_core.loc[shell_mask, 'x_plot'],
    df_snap_core.loc[shell_mask, 'y_plot'],
    df_snap_core.loc[shell_mask, 'z_plot'],
    c=subzone_ids[shell_mask], cmap=cmap_subzones,
    vmin=0, vmax=num_total_subzones - 1,
    s=8, alpha=0.9, edgecolors='none'
)
format_3d_axes(ax_shell, fr"Sub-Zones - Outer Shell ($r \geq {r_inner_threshold:.2f}$m)")

ax_cut = fig_sub.add_subplot(122, projection='3d')
ax_cut.scatter(
    df_snap_core.loc[cut_mask, 'x_plot'],
    df_snap_core.loc[cut_mask, 'y_plot'],
    df_snap_core.loc[cut_mask, 'z_plot'],
    c=subzone_ids[cut_mask], cmap=cmap_subzones,
    vmin=0, vmax=num_total_subzones - 1,
    s=8, alpha=0.9, edgecolors='none'
)
format_3d_axes(ax_cut, r"Sub-Zones - Internal View ($0 \leq y \leq 0.15$)")

plt.suptitle(f"Spectral Sub-Zone Assignment (Snapshot Frame {snapshot_frame})", fontsize=16, y=0.92)

out_path_sub = os.path.join(output_folder, f"spectral_subzones.{SAVE_FORMAT}")
plt.savefig(out_path_sub, dpi=SAVE_DPI, bbox_inches='tight')
plt.close(fig_sub)
print(f"Generated Sub-Zone plot: {out_path_sub}")