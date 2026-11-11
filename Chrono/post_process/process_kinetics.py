# 1_process_kinematics.py
# Loops through all Chrono DEM frames to calculate residence times, X=0 crossings, 
# and track the original core. Outputs a master CSV, summary text file, and 
# high-contrast original-core diagnostic plots.

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for HPC

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ==========================================
# 1. PARAMETERS & SETUP
# ==========================================
input_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/july_rounded/DEMO_OUTPUT/Emptying"
output_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Post_Processing/workflow_test"
os.makedirs(output_folder, exist_ok=True)

# ------------------------------------------
# PLOT SELECTION SWITCHES & THRESHOLDS
# ------------------------------------------
CORES_TO_EXIT              = 1.2    # X cores worth of pebbles exited
MAKE_N_CORES_PLOT          = True   # Frame 0: Core pebbles remaining after X cores exit
MAKE_FINAL_FRAME_CORE_PLOT = True   # Final Frame: Core pebbles remaining at end of run
SHOW_BOUNDARY_LINES        = False  # Draw dashed boundary lines on plots

SAVE_DPI = 300
SAVE_FORMAT = "png"

# Presentation font sizes
FONT_TITLE  = 20
FONT_LABEL  = 18
FONT_TICKS  = 16
FONT_LEGEND = 16

# Pebble row parameters
row_start = 0
row_end   = 155115
num_pebbles = row_end - row_start

# Frame parameters
start_step = 0
end_step   = 25000
dt         = 10

# Tilted Reactor Geometry (boundary tracking)
theta_deg    = 31.0
z_top        = -0.45
z_min        = -2.4
X_MIN_TARGET = 0.03

z_min_plot = z_min - 0.15
z_max_plot = z_top + 0.15

# ==========================================
# COORDINATE & PLOT HELPERS
# ==========================================
def get_rotated_coords(x, z, theta=31.0):
    theta_rad = np.radians(-theta)
    x_rot = x * np.cos(theta_rad) + z * np.sin(theta_rad)
    z_rot = -x * np.sin(theta_rad) + z * np.cos(theta_rad)
    return x_rot, z_rot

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

def format_presentation_3d_side_ax(ax, x_min_p, x_max_p, z_min_p, z_max_p, title_str=None):
    ax.set_xlabel("Straightened X (m)", fontsize=FONT_LABEL, labelpad=24)
    ax.set_zlabel("Straightened Z (m)", fontsize=FONT_LABEL, labelpad=24)
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.yaxis.set_ticklabels([])
    ax.yaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    
    ax.tick_params(axis='x', labelsize=FONT_TICKS, pad=8)
    ax.tick_params(axis='z', labelsize=FONT_TICKS, pad=8)
    ax.set_xlim(x_min_p, x_max_p)
    ax.set_zlim(z_min_p, z_max_p + 0.15)
    ax.set_aspect('equal')
    ax.view_init(elev=0, azim=-90)

    if title_str:
        ax.set_title(title_str, fontsize=FONT_TITLE, pad=20)

    ax.legend(
        loc='upper right',
        bbox_to_anchor=(0.92, 0.92),
        fontsize=FONT_LEGEND,
        markerscale=2.2,
        framealpha=0.92,
        edgecolor='silver'
    )

# ==========================================
# 2. SCAN ALL FRAMES (EVENT TRACKING)
# ==========================================
entry_steps     = np.full(num_pebbles, np.nan)
exit_steps      = np.full(num_pebbles, np.nan)
cross_y         = np.full(num_pebbles, np.nan)
cross_z         = np.full(num_pebbles, np.nan)
started_in_core = np.zeros(num_pebbles, dtype=bool)

print(f"Scanning frames {start_step} to {end_step} for events and crossings...")

for step in range(start_step, end_step + dt, dt):
    filepath = os.path.join(input_folder, f'step{step:06d}.csv')
    if not os.path.exists(filepath):
        continue

    df = pd.read_csv(
        filepath, skiprows=range(1, row_start + 1), nrows=num_pebbles, usecols=["x", "y", "z"]
    )

    x_rot, z_rot = get_rotated_coords(df['x'].values, df['z'].values, theta=theta_deg)
    in_vessel_mask = (z_rot >= z_min) & (z_rot <= z_top)

    if step == start_step:
        started_in_core = in_vessel_mask.copy()
        count_in_core_at_start = int(np.sum(started_in_core))
        df_frame0 = df.copy()

    # Track Entries
    entered_mask = (z_rot <= z_top) & np.isnan(entry_steps) & ~started_in_core
    entry_steps[entered_mask] = step

    # Track Exits
    eligible_to_exit = started_in_core | ~np.isnan(entry_steps)
    exited_mask = (z_rot < z_min) & np.isnan(exit_steps) & eligible_to_exit
    exit_steps[exited_mask] = step

    # Track X=0 Crossings
    x_center = x_rot[in_vessel_mask].mean() if np.any(in_vessel_mask) else 0.0
    x_plot = x_rot - x_center
    
    new_cross_mask = (x_plot > 0) & np.isnan(cross_y) & in_vessel_mask
    if np.any(new_cross_mask):
        cross_y[new_cross_mask] = df['y'].values[new_cross_mask]
        cross_z[new_cross_mask] = z_rot[new_cross_mask]

# ==========================================
# 3. CALCULATE METRICS & EXPORT CSV
# ==========================================
print("\nCalculating metrics and saving master CSV...")

residence_times = exit_steps - entry_steps
valid_new_mask  = ~np.isnan(residence_times) & (residence_times > 0)

df_master = pd.DataFrame({
    'pebble_id':       np.arange(num_pebbles),
    'started_in_core': started_in_core,
    'entry_step':      entry_steps,
    'exit_step':       exit_steps,
    'residence_time':  residence_times,
    'cross_y':         cross_y,
    'cross_z':         cross_z
})

csv_out_path = os.path.join(output_folder, "master_kinematics.csv")
df_master.to_csv(csv_out_path, index=False)
print(f"Saved master kinematics to: {csv_out_path}")

# ==========================================
# 4. GENERATE SUMMARY STATS (.TXT)
# ==========================================
core_exit_mask      = started_in_core & ~np.isnan(exit_steps)
final_bed_mask      = np.isnan(exit_steps) & ~np.isnan(entry_steps) & ~started_in_core
stayed_in_core_mask = started_in_core & np.isnan(exit_steps)

avg_residence = residence_times[valid_new_mask].mean() if np.any(valid_new_mask) else np.nan
max_residence = residence_times[valid_new_mask].max() if np.any(valid_new_mask) else np.nan

stats_lines = [
    "=== PEBBLE BED FLOW SUMMARY STATS ===",
    f"Total simulated frames: {end_step}",
    f"Total pebbles tracked: {num_pebbles}",
    "",
    f"Initial bed size (Frame {start_step}): {count_in_core_at_start}",
    f"Original pebbles that successfully exited: {np.sum(core_exit_mask)}",
    f"Original pebbles STILL in core at end: {np.sum(stayed_in_core_mask)}",
    "",
    f"Total NEW pebbles flowed completely through: {np.sum(valid_new_mask)}",
    f"New pebbles remaining in final bed: {np.sum(final_bed_mask)}",
    "",
    f"Average Residence Time (New Pebbles): {avg_residence:.1f} frames",
    f"Maximum Residence Time (New Pebbles): {max_residence:.0f} frames",
]

txt_out_path = os.path.join(output_folder, "summary_stats.txt")
with open(txt_out_path, "w") as f:
    f.write("\n".join(stats_lines))
print(f"Saved summary statistics to: {txt_out_path}")

# ==========================================
# 5. DIAGNOSTIC PLOT: REMAINING AFTER X CORES EXIT
# ==========================================
if MAKE_N_CORES_PLOT:
    print(f"\nGenerating Frame 0 diagnostic plot after {CORES_TO_EXIT:g} cores worth of pebbles exit...")
    
    target_exits     = int(round(CORES_TO_EXIT * count_in_core_at_start))
    valid_exit_steps = np.sort(exit_steps[~np.isnan(exit_steps)])
    total_exited     = len(valid_exit_steps)

    if total_exited >= target_exits and target_exits > 0:
        cutoff_step = valid_exit_steps[target_exits - 1]
        stayed_after_n_cores_mask = started_in_core & (np.isnan(exit_steps) | (exit_steps > cutoff_step))
    else:
        stayed_after_n_cores_mask = started_in_core & np.isnan(exit_steps)

    df0_plot = transform_to_shifted_straight_coords(
        df_frame0.copy(), theta=theta_deg, z_t=z_top, z_m=z_min, x_min_target=X_MIN_TARGET
    )
    df0_vis = df0_plot[(df0_plot['z_plot'] >= z_min_plot) & (df0_plot['z_plot'] <= z_max_plot)].copy()

    df_n_red  = df0_vis[stayed_after_n_cores_mask[df0_vis.index]]
    df_n_grey = df0_vis[~stayed_after_n_cores_mask[df0_vis.index]]

    fig_n = plt.figure(figsize=(12, 7.5))
    ax_n  = fig_n.add_subplot(111, projection='3d')

    # Light background bed so red stands out boldly
    if not df_n_grey.empty:
        ax_n.scatter(df_n_grey["x_plot"], df_n_grey["y_plot"], df_n_grey["z_plot"],
                     c='gainsboro', s=7, alpha=0.12, edgecolors='none', label='Exited Earlier')
    if not df_n_red.empty:
        ax_n.scatter(df_n_red["x_plot"], df_n_red["y_plot"], df_n_red["z_plot"],
                     c='#D32F2F', s=16, alpha=1.0, edgecolors='black', linewidths=0.25,
                     label=f'Remaining After {CORES_TO_EXIT:g} Cores Exit')

    if SHOW_BOUNDARY_LINES and not df0_vis.empty:
        x_line_n = np.array([df0_vis['x_plot'].min(), df0_vis['x_plot'].max()])
        ax_n.plot(x_line_n, [0, 0], [z_top, z_top], 'k--', linewidth=2.0)
        ax_n.plot(x_line_n, [0, 0], [z_min, z_min], 'k--', linewidth=2.0)

    x_min_0 = df0_vis['x_plot'].min() - 0.1
    x_max_0 = df0_vis['x_plot'].max() + 0.1
    format_presentation_3d_side_ax(
        ax_n, x_min_0, x_max_0, z_min_plot, z_max_plot,
        title_str=f"Frame {start_step}: Initial Bed Locations Remaining After {CORES_TO_EXIT:g} Cores Exit"
    )

    cores_str = str(CORES_TO_EXIT).replace('.', 'p')
    out_path_n = os.path.join(output_folder, f"original_core_{cores_str}_cores_frame{start_step}.{SAVE_FORMAT}")
    plt.savefig(out_path_n, dpi=SAVE_DPI, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig_n)
    print(f"Saved: {out_path_n}")

# ==========================================
# 6. DIAGNOSTIC PLOT: REMAINING AT END OF SIMULATION
# ==========================================
if MAKE_FINAL_FRAME_CORE_PLOT:
    print(f"\nGenerating final-frame ({end_step}) original-core diagnostic plot...")
    
    final_filepath = os.path.join(input_folder, f'step{end_step:06d}.csv')
    if os.path.exists(final_filepath):
        df_final = pd.read_csv(
            final_filepath, skiprows=range(1, row_start + 1), nrows=num_pebbles, usecols=["x", "y", "z"]
        )
        
        df_final_plot = transform_to_shifted_straight_coords(
            df_final, theta=theta_deg, z_t=z_top, z_m=z_min, x_min_target=X_MIN_TARGET
        )
        df_final_vis = df_final_plot[(df_final_plot['z_plot'] >= z_min_plot) & (df_final_plot['z_plot'] <= z_max_plot)].copy()

        df_f_red  = df_final_vis[stayed_in_core_mask[df_final_vis.index]]
        df_f_grey = df_final_vis[~stayed_in_core_mask[df_final_vis.index]]

        fig_f = plt.figure(figsize=(12, 7.5))
        ax_f  = fig_f.add_subplot(111, projection='3d')

        if not df_f_grey.empty:
            ax_f.scatter(df_f_grey["x_plot"], df_f_grey["y_plot"], df_f_grey["z_plot"],
                         c='gainsboro', s=7, alpha=0.12, edgecolors='none', label='Circulating Bed')
        if not df_f_red.empty:
            ax_f.scatter(df_f_red["x_plot"], df_f_red["y_plot"], df_f_red["z_plot"],
                         c='#D32F2F', s=16, alpha=1.0, edgecolors='black', linewidths=0.25,
                         label='Original Core (Never Exited)')
        else:
            ax_f.scatter([], [], [], c='#D32F2F', s=16, label='Original Core (0 Remaining - Cleared)')

        if SHOW_BOUNDARY_LINES and not df_final_vis.empty:
            x_line_f = np.array([df_final_vis['x_plot'].min(), df_final_vis['x_plot'].max()])
            ax_f.plot(x_line_f, [0, 0], [z_top, z_top], 'k--', linewidth=2.0)
            ax_f.plot(x_line_f, [0, 0], [z_min, z_min], 'k--', linewidth=2.0)

        x_min_f = df_final_vis['x_plot'].min() - 0.1
        x_max_f = df_final_vis['x_plot'].max() + 0.1
        format_presentation_3d_side_ax(
            ax_f, x_min_f, x_max_f, z_min_plot, z_max_plot,
            title_str=f"Frame {end_step}: Core Pebbles Remaining at End of Run"
        )

        out_path_f = os.path.join(output_folder, f"original_core_final_frame{end_step}.{SAVE_FORMAT}")
        plt.savefig(out_path_f, dpi=SAVE_DPI, bbox_inches='tight', pad_inches=0.2)
        plt.close(fig_f)
        print(f"Saved: {out_path_f}")

print("\nScript 1 Complete.")