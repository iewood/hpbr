# 2_visualize_residence.py
# Instantly merges master kinematics with a chosen snapshot frame to map 
# residence times onto 2D and 3D spatial projections.

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for HPC

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MaxNLocator
from scipy.stats import binned_statistic_2d
from mpl_toolkits.mplot3d import Axes3D

# ==========================================
# GLOBAL FONT SETTINGS
# ==========================================
plt.rcParams.update({
    'axes.labelsize': 18,
    'axes.titlesize': 20,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'figure.titlesize': 20,
})

# ==========================================
# 1. PARAMETERS & SETUP
# ==========================================
input_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/july_rounded/DEMO_OUTPUT/Emptying"
output_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Post_Processing/workflow_test"
os.makedirs(output_folder, exist_ok=True)

# ------------------------------------------
# PLOT SELECTION SWITCHES & VIEW OPTIONS
# ------------------------------------------
MAKE_POLAR_CONTINUOUS    = True   # Continuous viridis_r polar cross-section
MAKE_POLAR_DISCRETE      = True   # Discrete % range polar cross-section
MAKE_2D_SIDE_CONTINUOUS  = True   # 2D side-view (Outer Shell vs Internal Cut)
MAKE_2D_SIDE_DISCRETE    = True   # 2D side-view discrete % ranges
MAKE_3D_VOLUMETRIC       = True   # Full angled 3D view of entire core cylinder

# 3D Volumetric viewpoint: 'back' (azim=-45) or 'front' (azim=135)
VOLUMETRIC_VIEW = 'front'

SAVE_DPI = 300
SAVE_FORMAT = "png"

# Snapshot to visualize
snapshot_frame = 12000
row_start = 0
num_pebbles = 155115

# Tilted Reactor Geometry
theta_deg = 31.0
z_top = -0.45
z_min = -2.4
CORE_R = 0.75
r_inner_threshold = CORE_R - (1 * 0.06)

discrete_range_inc = 0.15  # 15% steps for discrete plots

def transform_to_shifted_straight_coords(df, theta=31.0, z_t=-0.45, z_m=-2.4, x_min_target=0.03):
    theta_rad = np.radians(-theta)
    x_rot = df['x'].values * np.cos(theta_rad) + df['z'].values * np.sin(theta_rad)
    z_rot = -df['x'].values * np.sin(theta_rad) + df['z'].values * np.cos(theta_rad)
    
    in_vessel_mask = (z_rot >= z_m) & (z_rot <= z_t)
    x_min_current = x_rot[in_vessel_mask].min() if np.any(in_vessel_mask) else x_rot.min()
        
    df['x_plot'] = x_rot - x_min_current + x_min_target
    df['y_plot'] = df['y']
    df['z_plot'] = z_rot
    return df

def format_2d_slice_ax(ax, title, x_min, x_max, z_min_c, z_max_c, show_xlabel=True, show_ylabel=True):
    ax.set_title(title, fontsize=18, fontweight='bold', pad=10)
    if show_xlabel: ax.set_xlabel("Straightened X (m)", fontsize=18, labelpad=10)
    else: ax.set_xlabel("")
    if show_ylabel: ax.set_ylabel("Straightened Z (m)", fontsize=18, labelpad=10)
    else: ax.set_ylabel("")

    ax.tick_params(axis='both', labelsize=15, pad=6)
    ax.set_xlim(x_min - 0.08, x_max + 0.08)
    ax.set_ylim(z_min_c - 0.08, z_max_c + 0.08)
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor("#F7F8FA")
    ax.grid(True, linestyle='--', alpha=0.45, color='#CCCCCC', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# ==========================================
# 2. LOAD MASTER DATA & CALCULATE POLAR BINS
# ==========================================
print("Loading master kinematics data...")
master_path = os.path.join(output_folder, "master_kinematics.csv")
df_master = pd.read_csv(master_path)

valid_mask = df_master['residence_time'].notna() & df_master['cross_y'].notna()
y_data = df_master.loc[valid_mask, 'cross_y'].values
z_data = df_master.loc[valid_mask, 'cross_z'].values
metric_data = df_master.loc[valid_mask, 'residence_time'].values

# Physical center of the core barrel cross-section
y_center = 0.0
z_center = -1.2225
r_data = np.sqrt((y_data - y_center)**2 + (z_data - z_center)**2)
theta_data = np.mod(np.arctan2(z_data - z_center, y_data - y_center), 2 * np.pi)

r_bins = np.concatenate(([0.0], np.arange(0.09, 0.75 + 0.03, 0.06)))
theta_bins = np.arange(0, 2 * np.pi + np.deg2rad(10), np.deg2rad(20))

stat_mean, _, _, _ = binned_statistic_2d(
    theta_data, r_data, metric_data, statistic='mean', bins=[theta_bins, r_bins]
)
lowest_bin_avg = np.nanmin(stat_mean)
T, R = np.meshgrid(theta_bins, r_bins)

if MAKE_POLAR_DISCRETE or MAKE_2D_SIDE_DISCRETE:
    norm_stat_mean = stat_mean / lowest_bin_avg
    discrete_edges = [1.0]
    while discrete_edges[-1] <= np.nanmax(norm_stat_mean):
        discrete_edges.append(discrete_edges[-1] * (1.0 + discrete_range_inc))
    discrete_edges = np.array(discrete_edges)
    
    cmap_base = plt.get_cmap('gist_rainbow', len(discrete_edges) - 1)
    norm = BoundaryNorm(discrete_edges, ncolors=cmap_base.N, clip=True)

# ==========================================
# 3. POLAR PLOTS (CONTINUOUS & DISCRETE)
# ==========================================
if MAKE_POLAR_CONTINUOUS:
    fig_pol, ax_pol = plt.subplots(figsize=(10, 8), subplot_kw={'projection': 'polar'})
    ax_pol.set_theta_zero_location("E")
    ax_pol.set_theta_direction(1)
    ax_pol.set_ylim(0, 0.75)
    ax_pol.grid(False)
    pc = ax_pol.pcolormesh(T, R, stat_mean.T, cmap='viridis_r', edgecolor='white', linewidth=0.25)
    cbar = plt.colorbar(pc, ax=ax_pol, pad=0.1, shrink=0.7, extend='both')
    cbar.set_label("Average Residence Time (Frames)", fontsize=18)
    ax_pol.set_title("Average Residence Time Polar Binning", va='bottom', fontsize=20)
    out_path = os.path.join(output_folder, f"yz_polar_continuous.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_pol)
    print("Generated Continuous Polar Plot.")

if MAKE_POLAR_DISCRETE:
    fig_disc, ax_disc = plt.subplots(figsize=(10, 8), subplot_kw={'projection': 'polar'})
    ax_disc.set_theta_zero_location("E")
    ax_disc.set_theta_direction(1)
    ax_disc.set_ylim(0, 0.75)
    ax_disc.grid(False)
    pc_disc = ax_disc.pcolormesh(T, R, norm_stat_mean.T, cmap=cmap_base, norm=norm, edgecolor='white', linewidth=0.25)
    
    cbar = plt.colorbar(pc_disc, ax=ax_disc, pad=0.1, shrink=0.7, ticks=(discrete_edges[:-1] + discrete_edges[1:]) / 2)
    cbar.set_label(f"Normalized Range Multiplier (Step = {int(discrete_range_inc * 100)}%)", fontsize=18)
    cbar.ax.set_yticklabels([f"{discrete_edges[i]:.2f} - {discrete_edges[i+1]:.2f}" for i in range(len(discrete_edges) - 1)])
    ax_disc.set_title(f"Discrete {int(discrete_range_inc * 100)}% Range Residence Time", va='bottom', fontsize=20)
    out_path = os.path.join(output_folder, f"yz_polar_discrete.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_disc)
    print("Generated Discrete Polar Plot.")

# ==========================================
# 4. LOAD SNAPSHOT & 2D/3D PROJECTIONS
# ==========================================
needs_snapshot = any([MAKE_2D_SIDE_CONTINUOUS, MAKE_2D_SIDE_DISCRETE, MAKE_3D_VOLUMETRIC])

if needs_snapshot:
    print(f"\nProcessing snapshot frame {snapshot_frame}...")
    snap_path = os.path.join(input_folder, f'step{snapshot_frame:06d}.csv')
    df_snap = pd.read_csv(snap_path, skiprows=range(1, row_start + 1), nrows=num_pebbles, usecols=["x", "y", "z"])

    df_snap['residence_time'] = df_master['residence_time']
    df_snap['norm_res_time'] = df_snap['residence_time'] / lowest_bin_avg

    df_snap = transform_to_shifted_straight_coords(df_snap, theta=theta_deg, z_t=z_top, z_m=z_min, x_min_target=0.03)
    valid_snap = df_snap[(df_snap['z_plot'] >= z_min) & (df_snap['z_plot'] <= z_top) & (df_snap['residence_time'] > 0)].copy()

    x_min, x_max = valid_snap['x_plot'].min(), valid_snap['x_plot'].max()
    z_min_c, z_max_c = valid_snap['z_plot'].min(), valid_snap['z_plot'].max()

    # Properly center Z relative to the cylinder midline (-1.2225 m)
    z_cyl_centered = valid_snap['z_plot'] - (-1.2225)
    r_cyl_plot = np.sqrt(valid_snap['y_plot']**2 + z_cyl_centered**2)

    # Shell mask strictly isolates the outer layer (y > 0)
    shell_mask = (r_cyl_plot >= r_inner_threshold) & (valid_snap['y_plot'] > 0)
    cut_mask = (valid_snap['y_plot'] >= 0) & (valid_snap['y_plot'] <= 0.15)

    shell_order = np.argsort(valid_snap['y_plot'].values[shell_mask])
    cut_order = np.argsort(-valid_snap['y_plot'].values[cut_mask])

    # ------------------------------------------
    # 2D CONTINUOUS SIDE-BY-SIDE
    # ------------------------------------------
    if MAKE_2D_SIDE_CONTINUOUS:
        fig, (ax_shell, ax_cut) = plt.subplots(1, 2, figsize=(20, 6.5), sharey=True, constrained_layout=True)
        
        sc = ax_shell.scatter(
            valid_snap['x_plot'].values[shell_mask][shell_order], valid_snap['z_plot'].values[shell_mask][shell_order],
            c=valid_snap['residence_time'].values[shell_mask][shell_order], cmap='viridis_r', s=25, alpha=1.0, zorder=2
        )
        format_2d_slice_ax(ax_shell, fr"Residence Time - Outer Shell ($r \geq {r_inner_threshold:.2f}$ m, $y > 0$)", x_min, x_max, z_min_c, z_max_c)
        
        ax_cut.scatter(
            valid_snap['x_plot'].values[cut_mask][cut_order], valid_snap['z_plot'].values[cut_mask][cut_order],
            c=valid_snap['residence_time'].values[cut_mask][cut_order], cmap='viridis_r', s=18, alpha=1.0, zorder=2
        )
        format_2d_slice_ax(ax_cut, r"Residence Time - Internal View ($0 \leq y \leq 0.15$ m)", x_min, x_max, z_min_c, z_max_c, False)
        
        cbar = fig.colorbar(sc, ax=[ax_shell, ax_cut], shrink=0.88, pad=0.02)
        cbar.set_label("Residence Time (Frames)", fontsize=18)
        
        out_path = os.path.join(output_folder, f"2d_side_continuous_frame{snapshot_frame}.{SAVE_FORMAT}")
        plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
        plt.close(fig)
        print("Generated 2D Continuous Side-by-Side Plot.")

    # ------------------------------------------
    # 2D DISCRETE SIDE-BY-SIDE
    # ------------------------------------------
    if MAKE_2D_SIDE_DISCRETE:
        fig, (ax_shell, ax_cut) = plt.subplots(1, 2, figsize=(20, 6.5), sharey=True, constrained_layout=True)
        
        sc = ax_shell.scatter(
            valid_snap['x_plot'].values[shell_mask][shell_order], valid_snap['z_plot'].values[shell_mask][shell_order],
            c=valid_snap['norm_res_time'].values[shell_mask][shell_order], cmap=cmap_base, norm=norm, s=25, alpha=1.0, zorder=2
        )
        format_2d_slice_ax(ax_shell, fr"Discrete Ranges - Outer Shell ($r \geq {r_inner_threshold:.2f}$ m, $y > 0$)", x_min, x_max, z_min_c, z_max_c)
        
        ax_cut.scatter(
            valid_snap['x_plot'].values[cut_mask][cut_order], valid_snap['z_plot'].values[cut_mask][cut_order],
            c=valid_snap['norm_res_time'].values[cut_mask][cut_order], cmap=cmap_base, norm=norm, s=18, alpha=1.0, zorder=2
        )
        format_2d_slice_ax(ax_cut, r"Discrete Ranges - Internal View ($0 \leq y \leq 0.15$ m)", x_min, x_max, z_min_c, z_max_c, False)
        
        cbar = fig.colorbar(sc, ax=[ax_shell, ax_cut], shrink=0.88, pad=0.02, ticks=(discrete_edges[:-1] + discrete_edges[1:]) / 2)
        cbar.set_label(f"Normalized Range Multiplier (Step = {int(discrete_range_inc * 100)}%)", fontsize=18)
        cbar.ax.set_yticklabels([f"{discrete_edges[i]:.2f} - {discrete_edges[i+1]:.2f}" for i in range(len(discrete_edges) - 1)])
        
        out_path = os.path.join(output_folder, f"2d_side_discrete_frame{snapshot_frame}.{SAVE_FORMAT}")
        plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
        plt.close(fig)
        print("Generated 2D Discrete Side-by-Side Plot.")

    # ------------------------------------------
    # 3D GENUINE VOLUMETRIC PLOT
    # ------------------------------------------
    if MAKE_3D_VOLUMETRIC:
        fig_3d = plt.figure(figsize=(13, 10))
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        
        sc_3d = ax_3d.scatter(
            valid_snap['x_plot'], valid_snap['y_plot'], valid_snap['z_plot'],
            c=valid_snap['residence_time'], cmap='viridis_r', s=6, alpha=0.6, edgecolors='none'
        )
        
        ax_3d.set_xlabel("Straightened X (m)", fontsize=16, labelpad=16)
        ax_3d.set_ylabel("Y (m)", fontsize=16, labelpad=18)
        ax_3d.set_zlabel("Straightened Z (m)", fontsize=16, labelpad=16)
        
        # Clean tick spacing along Y to prevent overlapping
        ax_3d.yaxis.set_major_locator(MaxNLocator(nbins=5, prune='both'))
        ax_3d.tick_params(axis='y', labelsize=14, pad=8)
        ax_3d.tick_params(axis='x', labelsize=14, pad=6)
        ax_3d.tick_params(axis='z', labelsize=14, pad=6)
        
        # Viewpoint selection
        if VOLUMETRIC_VIEW.lower() == 'front':
            ax_3d.view_init(elev=20, azim=135)
            view_label = "Front View"
        else:
            ax_3d.view_init(elev=20, azim=-45)
            view_label = "Back View"
        
        ax_3d.set_box_aspect([valid_snap['x_plot'].max() - valid_snap['x_plot'].min(), 
                              valid_snap['y_plot'].max() - valid_snap['y_plot'].min(), 
                              valid_snap['z_plot'].max() - valid_snap['z_plot'].min()])
        
        ax_3d.set_title(f"Full Volumetric Core Flow ({view_label}, Frame {snapshot_frame})", fontsize=20, pad=20)
        
        cbar = plt.colorbar(sc_3d, ax=ax_3d, pad=0.08, shrink=0.7)
        cbar.set_label("Residence Time (Frames)", fontsize=16)
        
        out_path = os.path.join(output_folder, f"3d_volumetric_{VOLUMETRIC_VIEW.lower()}_frame{snapshot_frame}.{SAVE_FORMAT}")
        plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
        plt.close(fig_3d)
        print(f"Generated 3D Volumetric Plot ({view_label}).")

print("\nScript 2 Complete.")