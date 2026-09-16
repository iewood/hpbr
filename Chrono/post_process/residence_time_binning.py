# calculates residence time of pebbles and creates plots aimed at showing distinct zones of residence time in the tilted reactor geometry.
# assumes cyclinder axis is along the x-axis, with y and z being the cross-sectional plane. The reactor is tilted by theta degrees from the horizontal.
import os
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for HPC

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from scipy.stats import binned_statistic_2d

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
row_end   = 155115
num_pebbles = row_end - row_start

# Frame parameters
start_step = 0
end_step = 25000
dt = 10

# Tilted Reactor Geometry
theta_deg = 31.0
z_top = -0.45 
z_min = -2.4  

# Increments for discrete plots (5%, 10%, 15%)
range_increments = [0.15,0.20]

# Snapshot parameters
snapshot_frame = 10000

def get_rotated_coords(x, z, theta=31.0):
    """Returns rotated X and Z coordinates."""
    theta_rad = np.radians(-theta)
    x_rot = x * np.cos(theta_rad) + z * np.sin(theta_rad)
    z_rot = -x * np.sin(theta_rad) + z * np.cos(theta_rad)
    return x_rot, z_rot

def transform_to_centered_straight_coords(df, theta=31.0, z_t=-0.45, z_m=-2.4):
    theta_rad = np.radians(-theta)
    
    x_rot = df['x'].values * np.cos(theta_rad) + df['z'].values * np.sin(theta_rad)
    z_rot = -df['x'].values * np.sin(theta_rad) + df['z'].values * np.cos(theta_rad)
    
    in_vessel_mask = (z_rot >= z_m) & (z_rot <= z_t)
    if np.any(in_vessel_mask):
        x_center = x_rot[in_vessel_mask].mean()
    else:
        x_center = 0.0
        
    df['x_plot'] = x_rot - x_center
    df['y_plot'] = df['y']
    df['z_plot'] = z_rot
    return df

# ==========================================
# 2. TRACK EVENTS & X=0 CROSSINGS
# ==========================================
entry_steps = np.full(num_pebbles, np.nan)
exit_steps = np.full(num_pebbles, np.nan)
cross_y = np.full(num_pebbles, np.nan)
cross_z = np.full(num_pebbles, np.nan)
started_in_core = np.zeros(num_pebbles, dtype=bool)

print(f"Scanning files to record events and X=0 crossings for {num_pebbles} pebbles...")

for step in range(start_step, end_step + dt, dt):
    filename = f'step{step:06d}.csv'
    filepath = os.path.join(input_folder, filename)

    if not os.path.exists(filepath):
        continue

    df = pd.read_csv(
        filepath,
        skiprows=range(1, row_start+1),
        nrows=num_pebbles,
        usecols=["x", "y", "z"]
    )

    x_rot, z_rot = get_rotated_coords(df['x'].values, df['z'].values, theta=theta_deg)
    in_vessel_mask = (z_rot >= z_min) & (z_rot <= z_top)

    if step == start_step:
        started_in_core = in_vessel_mask.copy()

    # Log Entries
    entered_mask = (z_rot <= z_top) & np.isnan(entry_steps) & ~started_in_core
    entry_steps[entered_mask] = step

    # Log Exits
    exited_mask = (z_rot < z_min) & np.isnan(exit_steps)
    exit_steps[exited_mask] = step

    # Calculate dynamic center for the current frame
    if np.any(in_vessel_mask):
        x_center = x_rot[in_vessel_mask].mean()
    else:
        x_center = 0.0
        
    x_plot = x_rot - x_center

    # Log coordinates the FIRST time a pebble is seen past X=0
    new_cross_mask = (x_plot > 0) & np.isnan(cross_y) & in_vessel_mask
    if np.any(new_cross_mask):
        cross_y[new_cross_mask] = df['y'].values[new_cross_mask]
        cross_z[new_cross_mask] = z_rot[new_cross_mask]

# ==========================================
# 3. CALCULATE METRICS & PREPARE PLOT DATA
# ==========================================
print("\nCalculating metrics and grouping binned data...")
residence_times = exit_steps - entry_steps

# We only care about pebbles that have a valid residence time AND crossed X=0
valid_mask = ~np.isnan(residence_times) & (residence_times > 0) & ~np.isnan(cross_y)

y_data = cross_y[valid_mask]
z_data = cross_z[valid_mask]
metric_data = residence_times[valid_mask]

if len(metric_data) > 0:
    # Center the coordinates for polar binning
    y_center = (y_data.max() + y_data.min()) / 2.0
    z_center = (z_data.max() + z_data.min()) / 2.0
    
    y_centered = y_data - y_center
    z_centered = z_data - z_center

    r_data = np.sqrt(y_centered**2 + z_centered**2)
    theta_data = np.mod(np.arctan2(z_centered, y_centered), 2 * np.pi)

    # ==========================================
    # 4. BINNING & STATISTICS
    # ==========================================
    # RADIAL BINS: Center core = 0.09m, Outer rings = 0.06m
    R_max = 0.75
    dr_outer = 0.06
    r_center = 0.09

    outer_edges = np.arange(r_center, R_max + dr_outer / 2, dr_outer)
    r_bins = np.concatenate(([0.0], outer_edges))

    # ANGULAR BINS: Fixed 20 degrees
    dtheta_deg = 20.0
    dtheta_rad = np.deg2rad(dtheta_deg)
    theta_bins = np.arange(0, 2 * np.pi + (dtheta_rad / 2), dtheta_rad)

    # Calculate Mean statistics for the bins
    stat_mean, _, _, _ = binned_statistic_2d(theta_data, r_data, metric_data, statistic='mean', bins=[theta_bins, r_bins])

    # Find the maximum and minimum average values across all bins (ignoring empty bins)
    highest_bin_avg = np.nanmax(stat_mean)
    lowest_bin_avg = np.nanmin(stat_mean)

    # ------------------------------------------
    # PRINTOUTS
    # ------------------------------------------
    print("\n" + "="*60)
    print("  OVERALL STATISTICS:")
    print(f"  - Total pebbles binned:      {len(metric_data)}")
    print(f"  - Absolute lowest time:      {metric_data.min():.0f} frames")
    print(f"  - Absolute highest time:     {metric_data.max():.0f} frames")
    print(f"  - Average overall time:      {metric_data.mean():.1f} frames")
    print(f"  - Lowest bin average:        {lowest_bin_avg:.1f} frames")
    print(f"  - Highest bin average:       {highest_bin_avg:.1f} frames")
    print("="*60)

    print("\n  BIN STATISTICS (Average Residence Time):")
    for i in range(len(theta_bins)-1):
        for j in range(len(r_bins)-1):
            b_mean = stat_mean[i, j]
            
            if not np.isnan(b_mean):  # Only print if the bin contains data
                t_min_deg, t_max_deg = np.rad2deg(theta_bins[i]), np.rad2deg(theta_bins[i+1])
                r_min_m, r_max_m = r_bins[j], r_bins[j+1]
                print(f"  * Theta [{t_min_deg:5.1f}°, {t_max_deg:5.1f}°] | R [{r_min_m:.2f}m, {r_max_m:.2f}m] -> Avg: {b_mean:7.1f} frames")
    print("="*60 + "\n")

    # ==========================================
    # 5. POLAR PLOTTING (CONTINUOUS)
    # ==========================================
    fig_pol, ax_pol = plt.subplots(figsize=(10, 8), subplot_kw={'projection': 'polar'})
    
    ax_pol.set_theta_zero_location("E")
    ax_pol.set_theta_direction(1)
    ax_pol.set_ylim(0, R_max)
    ax_pol.grid(False)  # Remove grid lines
    
    T, R = np.meshgrid(theta_bins, r_bins)
    
    pc = ax_pol.pcolormesh(T, R, stat_mean.T, cmap='viridis_r', edgecolor='white', linewidth=0.25)
    
    cbar_pol = plt.colorbar(pc, ax=ax_pol, pad=0.1, shrink=0.7, extend='both')
    cbar_pol.set_label("Average Residence Time (Frames)")
    
    ax_pol.set_title("Average Residence Time (All X>0 Crossings)\n"
                     f"Polar Binning ($r_{{center}} = 0.09$m, $dr_{{outer}} = 0.06$m, $d\\theta = {dtheta_deg}^\\circ$)\n"
                     f"N = {len(metric_data)} Pebbles", va='bottom', fontsize=14)
    
    plt.tight_layout()
    out_path_pol = os.path.join(output_folder, f"yz_polar_all_crossings.{SAVE_FORMAT}")
    plt.savefig(out_path_pol, dpi=SAVE_DPI, bbox_inches='tight')
    print(f"Success! Saved continuous polar plot to: {out_path_pol}")
    plt.close(fig_pol)

    # ==========================================
    # 6. POLAR PLOTTING (DISCRETE 5%, 10%, 15% RANGES)
    # ==========================================
    norm_stat_mean = stat_mean / lowest_bin_avg
    max_norm_val = np.nanmax(norm_stat_mean)

    for range_inc in range_increments:
        pct_label = f"{int(round(range_inc * 100))}%"
        
        # Build geometric boundaries based on range_inc
        discrete_edges = [1.0]
        while discrete_edges[-1] <= max_norm_val:
            discrete_edges.append(discrete_edges[-1] * (1.0 + range_inc))
        discrete_edges = np.array(discrete_edges)
        num_ranges = len(discrete_edges) - 1

        # Setup discrete colormap and normalization
        cmap_base = plt.get_cmap('gist_rainbow', num_ranges)
        norm = BoundaryNorm(discrete_edges, ncolors=cmap_base.N, clip=True)

        fig_disc, ax_disc = plt.subplots(figsize=(10, 8), subplot_kw={'projection': 'polar'})
        
        ax_disc.set_theta_zero_location("E")
        ax_disc.set_theta_direction(1)
        ax_disc.set_ylim(0, R_max)
        ax_disc.grid(False)  # Remove grid lines
        
        pc_disc = ax_disc.pcolormesh(T, R, norm_stat_mean.T, cmap=cmap_base, norm=norm, edgecolor='white', linewidth=0.25)
        
        # Calculate midpoints for tick locations
        tick_midpoints = (discrete_edges[:-1] + discrete_edges[1:]) / 2.0
        
        cbar_disc = plt.colorbar(pc_disc, ax=ax_disc, pad=0.1, shrink=0.7, ticks=tick_midpoints)
        cbar_disc.set_label(f"Normalized Range Multiplier (Step = {pct_label})")
        
        # Format colorbar tick labels to show ranges cleanly
        tick_labels = [f"{discrete_edges[i]:.2f} - {discrete_edges[i+1]:.2f}" for i in range(num_ranges)]
        cbar_disc.ax.set_yticklabels(tick_labels)

        ax_disc.set_title(f"Discrete {pct_label} Range Residence Time Bins\n"
                          f"Polar Binning ($r_{{center}} = 0.09$m, $dr_{{outer}} = 0.06$m, $d\\theta = {dtheta_deg}^\\circ$)\n"
                          f"N = {len(metric_data)} Pebbles", va='bottom', fontsize=14)
        
        plt.tight_layout()
        filename_out = f"yz_polar_discrete_ranges_{int(round(range_inc * 100))}pct.{SAVE_FORMAT}"
        out_path_disc = os.path.join(output_folder, filename_out)
        plt.savefig(out_path_disc, dpi=SAVE_DPI, bbox_inches='tight')
        print(f"Success! Saved discrete range polar plot ({pct_label}) to: {out_path_disc}")
        plt.close(fig_disc)

    # ==========================================
    # 7. SIDE-BY-SIDE 3D SIDE-VIEW SNAPSHOT (DISCRETE 10%)
    # ==========================================
    print(f"\nGenerating 3D side-view snapshot for frame {snapshot_frame}...")
    filepath_snap = os.path.join(input_folder, f'step{snapshot_frame:06d}.csv')

    if os.path.exists(filepath_snap):
        df_snap = pd.read_csv(
            filepath_snap,
            skiprows=range(1, row_start+1),
            nrows=num_pebbles,
            usecols=["x", "y", "z"]
        )
        
        # Assign full residence times to pebbles
        df_snap['residence_time'] = residence_times
        
        # Transform coords
        df_snap = transform_to_centered_straight_coords(df_snap, theta=theta_deg, z_t=z_top, z_m=z_min)
        
        # Filter for valid pebbles in vessel
        vessel_mask = (df_snap['z_plot'] >= z_min - 0.1) & (df_snap['z_plot'] <= z_top + 0.1)
        valid_snap_mask = vessel_mask & ~np.isnan(df_snap['residence_time']) & (df_snap['residence_time'] > 0)
        
        df_snap_valid = df_snap[valid_snap_mask].copy()
        
        # Normalize residence time against lowest_bin_avg
        df_snap_valid['norm_res_time'] = df_snap_valid['residence_time'] / lowest_bin_avg

        # Setup 15% discrete norm & cmap matching Section 6
        snap_range_inc = 0.15
        discrete_edges_10 = [1.0]
        max_snap_val = df_snap_valid['norm_res_time'].max()
        while discrete_edges_10[-1] <= max_snap_val:
            discrete_edges_10.append(discrete_edges_10[-1] * (1.0 + snap_range_inc))
        discrete_edges_10 = np.array(discrete_edges_10)
        num_snap_ranges = len(discrete_edges_10) - 1

        cmap_snap = plt.get_cmap('gist_rainbow', num_snap_ranges)
        norm_snap = BoundaryNorm(discrete_edges_10, ncolors=cmap_snap.N, clip=True)

        # Build Side-by-Side 3D Figure
        fig_side = plt.figure(figsize=(16, 8))

        # Dimensions for aspect ratio scaling
        x_dim = df_snap_valid['x_plot'].max() - df_snap_valid['x_plot'].min()
        y_dim = df_snap_valid['y_plot'].max() - df_snap_valid['y_plot'].min()
        z_dim = df_snap_valid['z_plot'].max() - df_snap_valid['z_plot'].min()

        # 1. Full Outer View (3D)
        ax_full = fig_side.add_subplot(121, projection='3d')
        sc_full = ax_full.scatter(
            df_snap_valid['x_plot'], df_snap_valid['y_plot'], df_snap_valid['z_plot'],
            c=df_snap_valid['norm_res_time'], cmap=cmap_snap, norm=norm_snap,
            s=7, alpha=0.8, edgecolors='none'
        )
        ax_full.set_title(f"3D Outer View (Frame {snapshot_frame})")
        ax_full.set_xlabel("Straightened X (m)")
        ax_full.set_ylabel("Y (m)")
        ax_full.set_zlabel("Straightened Z (m)")
        ax_full.set_box_aspect([x_dim, y_dim, z_dim])
        ax_full.view_init(elev=5, azim=-85)

        # 2. Cut-Open Vessel (y >= 0)
        ax_cut = fig_side.add_subplot(122, projection='3d')
        df_snap_cut = df_snap_valid[df_snap_valid['y_plot'] >= 0]
        sc_cut = ax_cut.scatter(
            df_snap_cut['x_plot'], df_snap_cut['y_plot'], df_snap_cut['z_plot'],
            c=df_snap_cut['norm_res_time'], cmap=cmap_snap, norm=norm_snap,
            s=7, alpha=0.8, edgecolors='none'
        )
        ax_cut.set_title(fr"3D Internal View ($y \geq 0$, Frame {snapshot_frame})")
        ax_cut.set_xlabel("Straightened X (m)")
        ax_cut.set_ylabel("Y (m)")
        ax_cut.set_zlabel("Straightened Z (m)")
        ax_cut.set_box_aspect([x_dim, y_dim, z_dim])
        ax_cut.view_init(elev=5, azim=-85)

        # Colorbar
        tick_midpoints_10 = (discrete_edges_10[:-1] + discrete_edges_10[1:]) / 2.0
        cbar_side = fig_side.colorbar(sc_cut, ax=[ax_full, ax_cut], pad=0.05, shrink=0.75, ticks=tick_midpoints_10)
        cbar_side.set_label("Normalized Residence Time Range Multiplier (Step = 15%)")
        
        tick_labels_10 = [f"{discrete_edges_10[i]:.2f} - {discrete_edges_10[i+1]:.2f}" for i in range(num_snap_ranges)]
        cbar_side.ax.set_yticklabels(tick_labels_10)

        plt.suptitle("3D Side-View Pebble Snapshots (Discrete 15% Residence Time Intervals)", fontsize=16, y=0.92)
        
        out_path_side = os.path.join(output_folder, f"side_view_3d_snapshot_frame{snapshot_frame}.{SAVE_FORMAT}")
        plt.savefig(out_path_side, dpi=SAVE_DPI, bbox_inches='tight')
        print(f"Success! Saved 3D side-view discrete snapshot plot to: {out_path_side}")
        plt.close(fig_side)
    else:
        print(f"Warning: Snapshot file step{snapshot_frame:06d}.csv not found.")