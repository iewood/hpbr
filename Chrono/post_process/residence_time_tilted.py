# counts residence time of pebbles in reactor and produces plots to visualize. Setup only for tilted geometry along the x-axis
import os
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ==========================================
# 1. PARAMETERS & SETUP
# ==========================================
input_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/july_straight/DEMO_OUTPUT/simple_dem/Empty"

# Where to save output images (subfolder of input_folder)
output_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Post_Processing/july_straight/"
os.makedirs(output_folder, exist_ok=True)

# ------------------------------------------
# PLOT SELECTION SWITCHES
# ------------------------------------------
MAKE_3D_PER_FRAME_PLOTS = False   # Section 4a: 3x 3D-subplot figure
MAKE_2D_GROUPED_PLOT    = True   # Section 4b: grouped 2D central-slice
MAKE_ROTATED_YZ_PLOT    = False    # Head-on rotated Y-Z central slice
MAKE_PUBLICATION_PLOT   = True   # Section 5: 2-panel 3D publication figure
MAKE_ORIGINAL_CORE_PLOT = True   # Section 6: frame-0 diagnostic plot

SHOW_BOUNDARY_LINES = True        # Draw dashed red z_top/z_min lines on all side-view plots

# Image save settings
SAVE_DPI = 300
SAVE_FORMAT = "png"  # e.g. "png", "pdf", "svg"

# Pebble row parameters
row_start = 0
row_end   = 155115 #july_rounded
# row_end = 188800 #july_half_round
num_pebbles = row_end - row_start

# Frame parameters
start_step = 0
end_step = 18000 #july_rounded
end_step = 20500  #july_half_round
dt = 6

# Tilted Reactor Geometry
theta_deg = 31.0
z_top = -0.45 # tilted July
z_min = -2.4  # tilted July
z_min = -2.25  # tilted July_half_ruond

# Which frames to visualize at the end
frames_to_plot = [9000, 12000, 16500]

def get_rotated_z(x, z, theta=31.0):
    """Calculates the straightened Z coordinate to check boundaries.
    Rotation is about the Y-axis (acts on x and z)."""
    theta_rad = np.radians(-theta)
    return -x * np.sin(theta_rad) + z * np.cos(theta_rad)

def transform_to_centered_straight_coords(df, theta=31.0, z_t=-0.45, z_m=-2.4):
    """
    Applies the rotation to stand the vessel straight up, then finds the
    midline of the in-vessel pebbles and centers the X coordinates around 0.
    Returns the dataframe with x_plot, y_plot, and z_plot columns.
    """
    theta_rad = np.radians(-theta)
    
    # Rotate
    x_rot = df['x'].values * np.cos(theta_rad) + df['z'].values * np.sin(theta_rad)
    z_rot = -df['x'].values * np.sin(theta_rad) + df['z'].values * np.cos(theta_rad)
    
    # Find geometric center in the rotated frame using ONLY in-vessel pebbles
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
# 2. TRACK ENTRY AND EXIT EVENTS
# ==========================================
entry_steps = np.full(num_pebbles, np.nan)
exit_steps = np.full(num_pebbles, np.nan)
started_in_core = np.zeros(num_pebbles, dtype=bool)

print(f"Scanning files to record events for {num_pebbles} pebbles...")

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

    z_rot = get_rotated_z(df['x'].values, df['z'].values, theta=theta_deg)

    # -- FRAME 0 SNAPSHOT --
    if step == start_step:
        started_in_core = (z_rot >= z_min) & (z_rot <= z_top)
        count_in_core_at_start = np.sum(started_in_core)
        df_frame0 = df.copy()

    # -- LOG ENTRIES --
    entered_mask = (z_rot <= z_top) & np.isnan(entry_steps) & ~started_in_core
    entry_steps[entered_mask] = step

    # -- LOG EXITS --
    exited_mask = (z_rot < z_min) & np.isnan(exit_steps)
    exit_steps[exited_mask] = step

# ==========================================
# 3. CALCULATE ULTIMATE RESIDENCE TIME
# ==========================================
print("\nCalculating final residence times...")

print(f"Total pebbles between z_top and z_min at the first frame (step {start_step}): {count_in_core_at_start}")

residence_times = exit_steps - entry_steps
valid_mask = ~np.isnan(residence_times) & (residence_times > 0)
print(f"Total valid new pebbles (full journey): {np.sum(valid_mask)}")

if np.any(valid_mask):
    avg_residence = residence_times[valid_mask].mean()
    max_residence = residence_times[valid_mask].max()
    print(f"Average residence time (of counted pebbles): {avg_residence:.1f} frames")
    print(f"Longest residence time of any pebble that exited: {max_residence:.0f} frames")
else:
    print("No pebbles with a valid full residence time to average.")

core_exit_mask = started_in_core & ~np.isnan(exit_steps)
print(f"Total original core pebbles that successfully exited: {np.sum(core_exit_mask)}")

# UPDATED: Exclude 'started_in_core' so the final bed is strictly new pebbles
final_bed_mask = np.isnan(exit_steps) & ~np.isnan(entry_steps) & ~started_in_core
print(f"Total NEW pebbles still resident at final frame (Final Bed): {np.sum(final_bed_mask)}")

print("\nCumulative pebbles that have fully circulated the core (entered at z_top, exited at z_min):")
for f in frames_to_plot:
    circulated_by_f = np.sum(valid_mask & (exit_steps <= f))
    print(f"  By frame {f}: {circulated_by_f} pebbles")

final_metric = np.full(num_pebbles, np.nan)
final_metric[valid_mask] = residence_times[valid_mask]

# UPDATED: Assign -1 to ALL pebbles that started in the core, overriding non-exits
final_metric[started_in_core] = -1   # Initial Bed

# Assign -2 ONLY to new pebbles that never exited
final_metric[final_bed_mask] = -2    # Final Bed

stayed_in_core_mask = started_in_core & np.isnan(exit_steps)
print(f"Original core pebbles that never exit by the end of the run: {np.sum(stayed_in_core_mask)}")

# ==========================================
# 4. 3D & 2D VISUALIZATION (STRAIGHTENED & CENTERED)
# ==========================================
dx = 0.5

# Since we plot in straight coordinates, the z_bounds are just standard margins!
z_min_plot = z_min - 0.15
z_max_plot = z_top + 0.15

slice_2d_data = []

if MAKE_3D_PER_FRAME_PLOTS or MAKE_2D_GROUPED_PLOT or MAKE_ROTATED_YZ_PLOT:
    for plot_step in frames_to_plot:
        filename = f'step{plot_step:06d}.csv'
        filepath = os.path.join(input_folder, filename)

        if not os.path.exists(filepath):
            print(f"Skipping {filename} - file not found.")
            continue

        print(f"\nProcessing and generating plots for frame {plot_step}...")
        df_plot = pd.read_csv(
            filepath,
            skiprows=range(1, row_start+1),
            nrows=num_pebbles,
            usecols=["x", "y", "z"]
        )

        df_plot['metric'] = final_metric
        
        # Apply Global Straightening and Centering
        df_plot = transform_to_centered_straight_coords(df_plot, theta=theta_deg, z_t=z_top, z_m=z_min)

        df_vis = df_plot[
            (df_plot['z_plot'] >= z_min_plot) &
            (df_plot['z_plot'] <= z_max_plot)
        ].dropna(subset=['metric']).copy()

        new_pebbles_mask = df_vis['metric'] > 0
        if np.any(new_pebbles_mask):
            dynamic_min = df_vis[new_pebbles_mask]['metric'].min()
            dynamic_max = df_vis[new_pebbles_mask]['metric'].max()
        else:
            dynamic_min, dynamic_max = 0, 1000

        df_full_core = df_vis[df_vis['metric'] == -1]
        df_full_final = df_vis[df_vis['metric'] == -2]
        df_full_new  = df_vis[new_pebbles_mask]

        # SIDE view (Sliced at Y > 0)
        df_slice_side = df_vis[df_vis['y_plot'] > 0]
        df_slice_side_core = df_slice_side[df_slice_side['metric'] == -1]
        df_slice_side_final = df_slice_side[df_slice_side['metric'] == -2]
        df_slice_side_new  = df_slice_side[df_slice_side['metric'] > 0]

        # HEAD-ON view (Sliced at Centered X > 0)
        df_slice_headon = df_vis[df_vis['x_plot'] > 0]
        df_slice_headon_core = df_slice_headon[df_slice_headon['metric'] == -1]
        df_slice_headon_final = df_slice_headon[df_slice_headon['metric'] == -2]
        df_slice_headon_new  = df_slice_headon[df_slice_headon['metric'] > 0]

        # Central slice for the 2D side-view figure (Slice on Y)
        df_slice_2d = df_vis[np.abs(df_vis['y_plot']) <= dx / 2]
        slice_2d_data.append({
            'step': plot_step,
            'core': df_slice_2d[df_slice_2d['metric'] == -1],
            'final': df_slice_2d[df_slice_2d['metric'] == -2],
            'new': df_slice_2d[df_slice_2d['metric'] > 0],
            'vmin': dynamic_min,
            'vmax': dynamic_max
        })

        # ---------------------------------------------------------
        # 3D FIGURE GENERATION (1 per frame)
        # ---------------------------------------------------------
        if MAKE_3D_PER_FRAME_PLOTS:
            fig = plt.figure(figsize=(22, 8))
            fig.suptitle(f'Frame {plot_step}: Straightened & Centered 3D Flow', fontsize=16)

            ax1 = fig.add_subplot(131, projection='3d')
            if not df_full_core.empty:
                ax1.scatter(df_full_core["x_plot"], df_full_core["y_plot"], df_full_core["z_plot"],
                            c='grey', s=8, alpha=1.0, edgecolors='none', label='Initial Bed')
            if not df_full_final.empty:
                ax1.scatter(df_full_final["x_plot"], df_full_final["y_plot"], df_full_final["z_plot"],
                            c='silver', s=8, alpha=1.0, edgecolors='none', label='Final Bed')
            if not df_full_new.empty:
                ax1.scatter(df_full_new["x_plot"], df_full_new["y_plot"], df_full_new["z_plot"],
                            c=df_full_new["metric"], cmap="viridis_r", s=8, alpha=0.8,
                            edgecolors='none', vmin=dynamic_min, vmax=dynamic_max)
            ax1.set_xlabel("Centered X")
            ax1.set_ylabel("Y")
            ax1.set_zlabel("Straightened Z")
            ax1.set_aspect('equal')
            ax1.set_zlim(z_min_plot, z_max_plot)
            ax1.set_title("Outside View (All Pebbles)")
            ax1.view_init(elev=0, azim=-90)
            if SHOW_BOUNDARY_LINES and not df_vis.empty:
                x_line = np.array([df_vis['x_plot'].min(), df_vis['x_plot'].max()])
                ax1.plot(x_line, [0, 0], [z_top, z_top], 'r--', linewidth=1.5)
                ax1.plot(x_line, [0, 0], [z_min, z_min], 'r--', linewidth=1.5)

            ax2 = fig.add_subplot(132, projection='3d')
            if not df_slice_side_core.empty:
                ax2.scatter(df_slice_side_core["x_plot"], df_slice_side_core["y_plot"], df_slice_side_core["z_plot"],
                            c='grey', s=8, alpha=1.0, edgecolors='none')
            if not df_slice_side_final.empty:
                ax2.scatter(df_slice_side_final["x_plot"], df_slice_side_final["y_plot"], df_slice_side_final["z_plot"],
                            c='silver', s=8, alpha=1.0, edgecolors='none')
            if not df_slice_side_new.empty:
                ax2.scatter(df_slice_side_new["x_plot"], df_slice_side_new["y_plot"], df_slice_side_new["z_plot"],
                            c=df_slice_side_new["metric"], cmap="viridis_r", s=8, alpha=1.0,
                            edgecolors='none', vmin=dynamic_min, vmax=dynamic_max)
            ax2.set_xlabel("Centered X")
            ax2.set_ylabel("Y")
            ax2.set_zlabel("Straightened Z")
            ax2.set_aspect('equal')
            ax2.set_zlim(z_min_plot, z_max_plot)
            ax2.set_title("Inside View (Sliced at Y > 0)")
            ax2.view_init(elev=0, azim=-90)
            if SHOW_BOUNDARY_LINES and not df_slice_side.empty:
                x_line2 = np.array([df_slice_side['x_plot'].min(), df_slice_side['x_plot'].max()])
                ax2.plot(x_line2, [0, 0], [z_top, z_top], 'r--', linewidth=1.5)
                ax2.plot(x_line2, [0, 0], [z_min, z_min], 'r--', linewidth=1.5)

            ax3 = fig.add_subplot(133, projection='3d')
            if not df_slice_headon_core.empty:
                ax3.scatter(df_slice_headon_core["x_plot"], df_slice_headon_core["y_plot"], df_slice_headon_core["z_plot"],
                            c='grey', s=8, alpha=1.0, edgecolors='none')
            if not df_slice_headon_final.empty:
                ax3.scatter(df_slice_headon_final["x_plot"], df_slice_headon_final["y_plot"], df_slice_headon_final["z_plot"],
                            c='silver', s=8, alpha=1.0, edgecolors='none')
            if not df_slice_headon_new.empty:
                sc3 = ax3.scatter(df_slice_headon_new["x_plot"], df_slice_headon_new["y_plot"], df_slice_headon_new["z_plot"],
                                    c=df_slice_headon_new["metric"], cmap="viridis_r", s=8, alpha=1.0,
                                    edgecolors='none', vmin=dynamic_min, vmax=dynamic_max)
                cbar = plt.colorbar(sc3, ax=ax3, pad=0.1, shrink=0.8, extend='min')
                cbar.set_label("Residence Time (Frames)")
            ax3.set_xlabel("Centered X")
            ax3.set_ylabel("Y")
            ax3.set_zlabel("Straightened Z")
            ax3.set_aspect('equal')
            ax3.set_zlim(z_min_plot, z_max_plot)
            ax3.set_title("Inside View (Sliced at Centered X > 0)")
            ax3.view_init(elev=0, azim=180)

            plt.tight_layout()
            out_path = os.path.join(output_folder, f"3d_macro_flow_frame{plot_step}.{SAVE_FORMAT}")
            plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
            print(f"Saved: {out_path}")
            plt.close(fig)

        # ---------------------------------------------------------
        # ROTATED Y-Z CENTRAL SLICE PLOT (Centered X ~ 0)
        # ---------------------------------------------------------
        if MAKE_ROTATED_YZ_PLOT:
            # Filter slice around Centered X = 0
            df_slice_yz = df_vis[np.abs(df_vis['x_plot']) <= dx / 2].copy()

            fig_yz, ax_yz = plt.subplots(figsize=(6, 10))

            df_yz_core  = df_slice_yz[df_slice_yz['metric'] == -1]
            df_yz_final = df_slice_yz[df_slice_yz['metric'] == -2]
            df_yz_new   = df_slice_yz[df_slice_yz['metric'] > 0]

            if not df_yz_core.empty:
                ax_yz.scatter(df_yz_core['y_plot'], df_yz_core['z_plot'],
                              c='grey', s=12, edgecolors='none', label='Initial Bed')

            if not df_yz_final.empty:
                ax_yz.scatter(df_yz_final['y_plot'], df_yz_final['z_plot'],
                              c='silver', s=12, edgecolors='none', label='Final Bed')

            if not df_yz_new.empty:
                sc_yz = ax_yz.scatter(
                    df_yz_new['y_plot'], df_yz_new['z_plot'], 
                    c=df_yz_new['metric'], cmap='viridis_r', s=12,
                    edgecolors='none', vmin=dynamic_min, vmax=dynamic_max
                )
                cbar = plt.colorbar(sc_yz, ax=ax_yz, shrink=0.8, extend='min')
                cbar.set_label("Residence Time (Frames)")

            # Boundary lines intentionally omitted for this plot based on user request.

            ax_yz.set_xlabel("Y Position")
            ax_yz.set_ylabel("Straightened Z Position")
            ax_yz.set_title(f"Head-On Midline Slice (Frame {plot_step})\n(|X_Centered| $\leq$ {dx/2})")
            ax_yz.set_aspect('equal')
            ax_yz.grid(True, linestyle=':', alpha=0.5)
            ax_yz.legend(loc='upper right')

            plt.tight_layout()
            out_path_yz = os.path.join(output_folder, f"yz_slice_frame{plot_step}.{SAVE_FORMAT}")
            plt.savefig(out_path_yz, dpi=SAVE_DPI, bbox_inches='tight')
            print(f"Saved: {out_path_yz}")
            plt.close(fig_yz)

    # ---------------------------------------------------------
    # GROUPED 2D FIGURE GENERATION
    # ---------------------------------------------------------
    if MAKE_2D_GROUPED_PLOT:
        print("\nGenerating grouped 2D time-lapse...")
        num_frames = len(slice_2d_data)

        if num_frames > 0:
            fig2d, axes = plt.subplots(1, num_frames, figsize=(7 * num_frames, 10))
            fig2d.suptitle(f"Straightened 2D Central Slices ($|Y| \leq$ {dx/2})", fontsize=18)

            if num_frames == 1:
                axes = [axes]

            global_2d_vmin = min([d['vmin'] for d in slice_2d_data])
            global_2d_vmax = max([d['vmax'] for d in slice_2d_data])

            sc2d = None
            for i, data in enumerate(slice_2d_data):
                ax = axes[i]
                df_core = data['core']
                df_final = data['final']
                df_new = data['new']

                if not df_core.empty:
                    ax.scatter(df_core["x_plot"], df_core["z_plot"],
                               c='grey', s=12, alpha=1.0, edgecolors='none', label='Initial Bed')

                if not df_final.empty:
                    ax.scatter(df_final["x_plot"], df_final["z_plot"],
                               c='silver', s=12, alpha=1.0, edgecolors='none', label='Final Bed')

                if not df_new.empty:
                    sc2d = ax.scatter(df_new["x_plot"], df_new["z_plot"],
                                      c=df_new["metric"], cmap="viridis_r", s=12, alpha=1.0,
                                      edgecolors='none', vmin=global_2d_vmin, vmax=global_2d_vmax)

                ax.set_xlabel("Centered X Coordinate")
                ax.set_ylabel("Straightened Z Coordinate")
                ax.set_aspect('equal')
                ax.set_ylim(z_min_plot, z_max_plot)
                ax.set_title(f"Frame {data['step']}\n(Range: {int(data['vmin'])}f - {int(data['vmax'])}f)")

                if SHOW_BOUNDARY_LINES:
                    ax.axhline(z_top, color='r', linestyle='--', linewidth=1.5)
                    ax.axhline(z_min, color='r', linestyle='--', linewidth=1.5)

                if i == 0:
                    ax.legend(loc='upper right')

            if sc2d is not None:
                cbar_ax = fig2d.add_axes([0.92, 0.15, 0.02, 0.7])
                cbar = fig2d.colorbar(sc2d, cax=cbar_ax, extend='min')
                cbar.set_label("Residence Time (Frames)")

                plt.subplots_adjust(right=0.9)

            out_path = os.path.join(output_folder, f"2d_grouped_timelapse.{SAVE_FORMAT}")
            plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
            print(f"Saved: {out_path}")
            plt.close(fig2d)

# ==========================================
# 5. SIDE-BY-SIDE PUBLICATION PLOT (BOTH 3D)
# ==========================================
if MAKE_PUBLICATION_PLOT:
    if len(frames_to_plot) >= 2:
        paper_frame = frames_to_plot[1]
    else:
        paper_frame = frames_to_plot[0]

    filename = f'step{paper_frame:06d}.csv'
    filepath = os.path.join(input_folder, filename)

    if os.path.exists(filepath):
        print(f"\nGenerating side-by-side publication plot for Frame {paper_frame}...")
        df_paper = pd.read_csv(
            filepath,
            skiprows=range(1, row_start+1),
            nrows=num_pebbles,
            usecols=["x", "y", "z"]
        )
        df_paper['metric'] = final_metric
        df_paper = transform_to_centered_straight_coords(df_paper, theta=theta_deg, z_t=z_top, z_m=z_min)

        df_vis = df_paper[
            (df_paper['z_plot'] >= z_min_plot) &
            (df_paper['z_plot'] <= z_max_plot)
        ].dropna(subset=['metric']).copy()

        new_pebbles_mask = df_vis['metric'] > 0
        if np.any(new_pebbles_mask):
            dynamic_min = df_vis[new_pebbles_mask]['metric'].min()
            dynamic_max = df_vis[new_pebbles_mask]['metric'].max()
        else:
            dynamic_min, dynamic_max = 0, 1000

        # Initialize Figure
        fig_paper = plt.figure(figsize=(16, 8))
        x_min_val, x_max_val = df_vis['x_plot'].min(), df_vis['x_plot'].max()
        sc_main = None

        # ------------------------------------------
        # RIGHT PANE: CENTER SLICE (Y > 0)
        # ------------------------------------------
        ax_in = fig_paper.add_subplot(122, projection='3d')

        df_right = df_vis[df_vis['y_plot'] > 0]
        df_r_core = df_right[df_right['metric'] == -1]
        df_r_final = df_right[df_right['metric'] == -2]
        df_r_new  = df_right[df_right['metric'] > 0]

        if not df_r_core.empty:
            ax_in.scatter(df_r_core["x_plot"], df_r_core["y_plot"], df_r_core["z_plot"],
                          c='grey', s=8, alpha=1.0, edgecolors='none')
        if not df_r_final.empty:
            ax_in.scatter(df_r_final["x_plot"], df_r_final["y_plot"], df_r_final["z_plot"],
                          c='silver', s=8, alpha=1.0, edgecolors='none')
        if not df_r_new.empty:
            sc_main = ax_in.scatter(df_r_new["x_plot"], df_r_new["y_plot"], df_r_new["z_plot"],
                          c=df_r_new["metric"], cmap="viridis_r", s=8, alpha=1.0,
                          edgecolors='none', vmin=dynamic_min, vmax=dynamic_max)

        ax_in.set_xlabel("Centered X Position (m)")
        ax_in.set_zlabel("Straightened Z Position (m)")
        ax_in.set_aspect('equal')
        ax_in.set_zlim(z_min_plot, z_max_plot)

        # Remove Y-labels, hide background panes
        ax_in.yaxis.set_ticklabels([])
        ax_in.grid(False)
        ax_in.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax_in.view_init(elev=0, azim=-90)
        ax_in.set_xlim(min(x_min_val, x_max_val), max(x_min_val, x_max_val))
        
        if SHOW_BOUNDARY_LINES:
            x_line_pub = np.array([x_min_val, x_max_val])
            ax_in.plot(x_line_pub, [0, 0], [z_top, z_top], 'r--', linewidth=1.5)
            ax_in.plot(x_line_pub, [0, 0], [z_min, z_min], 'r--', linewidth=1.5)

        # ------------------------------------------
        # LEFT PANE: OUTER WALL (Y <= 0)
        # ------------------------------------------
        ax_out = fig_paper.add_subplot(121, projection='3d')

        df_left = df_vis[df_vis['y_plot'] <= 0]
        df_l_core = df_left[df_left['metric'] == -1]
        df_l_final = df_left[df_left['metric'] == -2]
        df_l_new  = df_left[df_left['metric'] > 0]

        if not df_l_core.empty:
            ax_out.scatter(df_l_core["x_plot"], df_l_core["y_plot"], df_l_core["z_plot"],
                           c='grey', s=8, alpha=1.0, edgecolors='none', label='Initial Bed')
        if not df_l_final.empty:
            ax_out.scatter(df_l_final["x_plot"], df_l_final["y_plot"], df_l_final["z_plot"],
                           c='silver', s=8, alpha=1.0, edgecolors='none', label='Final Bed')
        if not df_l_new.empty:
            sc_main = ax_out.scatter(df_l_new["x_plot"], df_l_new["y_plot"], df_l_new["z_plot"],
                                     c=df_l_new["metric"], cmap="viridis_r", s=8, alpha=0.8,
                                     edgecolors='none', vmin=dynamic_min, vmax=dynamic_max)

        ax_out.set_xlabel("Centered X Position (m)")
        ax_out.set_zlabel("Straightened Z Position (m)")
        ax_out.set_aspect('equal')
        ax_out.set_zlim(z_min_plot, z_max_plot)

        # Remove Y-labels, hide background panes
        ax_out.yaxis.set_ticklabels([])
        ax_out.grid(False)
        ax_out.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax_out.view_init(elev=0, azim=-90)
        ax_out.set_xlim(min(x_min_val, x_max_val), max(x_min_val, x_max_val))
        ax_out.legend(loc='upper right', bbox_to_anchor=(0.95, 0.95))
        
        if SHOW_BOUNDARY_LINES:
            ax_out.plot(x_line_pub, [0, 0], [z_top, z_top], 'r--', linewidth=1.5)
            ax_out.plot(x_line_pub, [0, 0], [z_min, z_min], 'r--', linewidth=1.5)

        # ------------------------------------------
        # SHARED COLORBAR FORMATTING
        # ------------------------------------------
        plt.tight_layout()
        fig_paper.subplots_adjust(right=0.90)

        cbar_ax = fig_paper.add_axes([0.92, 0.15, 0.02, 0.7])
        if sc_main is not None:
            cbar = fig_paper.colorbar(sc_main, cax=cbar_ax, extend='min')
            cbar.set_label("Residence Time (Frames)", fontsize=12)
        else:
            cbar_ax.axis('off')
            print("  Note: no pebbles with a valid residence time in this frame; skipping colorbar.")

        # Save
        out_path = os.path.join(output_folder, f"residence_time_comparison_{paper_frame}.{SAVE_FORMAT}")
        plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
        print(f"Success! Figure saved as {out_path}")
        plt.close(fig_paper)

    else:
        print(f"Could not generate final plot. File {filename} not found.")

# ==========================================
# 6. FRAME 0: ORIGINAL CORE PEBBLES THAT NEVER EXIT
# ==========================================
if MAKE_ORIGINAL_CORE_PLOT:
    print("\nGenerating frame-0 original-core diagnostic plot...")
    
    # Process straight coordinates for Frame 0
    df0_plot = transform_to_centered_straight_coords(df_frame0, theta=theta_deg, z_t=z_top, z_m=z_min)

    df0_vis = df0_plot[
        (df0_plot['z_plot'] >= z_min_plot) &
        (df0_plot['z_plot'] <= z_max_plot)
    ].copy()

    red_mask0 = stayed_in_core_mask[df0_vis.index]
    df0_red = df0_vis[red_mask0]
    df0_grey = df0_vis[~red_mask0]
    print(f"  {len(df0_red)} original-core pebbles never exit (red) vs {len(df0_grey)} other pebbles (grey).")

    fig0 = plt.figure(figsize=(10, 8))
    ax0 = fig0.add_subplot(111, projection='3d')

    if not df0_grey.empty:
        ax0.scatter(df0_grey["x_plot"], df0_grey["y_plot"], df0_grey["z_plot"],
                    c='grey', s=8, alpha=0.25, edgecolors='none', label='Other Pebbles')
    if not df0_red.empty:
        ax0.scatter(df0_red["x_plot"], df0_red["y_plot"], df0_red["z_plot"],
                    c='red', s=8, alpha=1.0, edgecolors='none', label='Original Core, Never Exits')

    ax0.set_xlabel("Centered X")
    ax0.set_ylabel("Y")
    ax0.set_zlabel("Straightened Z")
    ax0.set_aspect('equal')
    ax0.set_zlim(z_min_plot, z_max_plot)
    ax0.set_title(f"Frame {start_step}: Original Core Pebbles That Never Exit")
    ax0.view_init(elev=0, azim=-90)
    ax0.legend(loc='upper right')

    if SHOW_BOUNDARY_LINES and not df0_vis.empty:
        x_line0 = np.array([df0_vis['x_plot'].min(), df0_vis['x_plot'].max()])
        ax0.plot(x_line0, [0, 0], [z_top, z_top], 'k--', linewidth=1.5)
        ax0.plot(x_line0, [0, 0], [z_min, z_min], 'k--', linewidth=1.5)

    out_path = os.path.join(output_folder, f"original_core_frame{start_step}.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.close(fig0)

print("\nAll requested plots complete.")