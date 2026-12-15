# 2_visualize_residence.py  (recycling version)
# Maps residence times onto a cross-section and onto one snapshot frame.
# Reads pass_events.csv from 1_process_kinematics.py plus ONE raw snapshot file.
# Geometry and paths come from pbr_common.py (same folder).
#
# Cross-section (polar) plots: every completed pass, placed where it crossed CROSS_PLANE
#   (perpendicular to the cylinder axis). Angle phi = atan2(u, y): 0 deg = +y,
#   90 deg = top wall, 270 deg = bottom wall (same convention as the original scripts).
# Snapshot plots (original coordinates): each pebble is colored by the residence time
#   of the pass it is on at the snapshot. Pebbles whose current pass had not finished
#   by the end of the run have no residence time and are left out (count is printed).

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for HPC

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MaxNLocator
from scipy.stats import binned_statistic_2d
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from pbr_common import (
    output_folder, EVENTS_CSV, CORE_R,
    core_masks, to_cyl_frame, list_frames, read_frame, nearest_frame, current_pass_at,
)

plt.rcParams.update({
    'axes.labelsize': 18, 'axes.titlesize': 20,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'figure.titlesize': 20,
})

# ==========================================
# 1. SCRIPT SETTINGS
# ==========================================
MAKE_POLAR_CONTINUOUS    = True   # Continuous viridis_r polar cross-section
MAKE_POLAR_DISCRETE      = True   # Discrete % range polar cross-section
MAKE_2D_SIDE_CONTINUOUS  = True   # 2D side-view (Outer Shell vs Internal Cut)
MAKE_2D_SIDE_DISCRETE    = True   # 2D side-view discrete % ranges
MAKE_3D_VOLUMETRIC       = True   # Angled 3D view of the core

VOLUMETRIC_VIEW = 'front'         # 'front' (azim=135) or 'back' (azim=-45)

SAVE_DPI = 300
SAVE_FORMAT = "png"

# Snapshot step. None = middle of the run. Choose a step well before the end of the run
# so most pebbles in the core are on a pass that finished (see printed coverage).
SNAPSHOT_STEP = None

SHELL_THICKNESS = 0.06            # outer shell: r >= CORE_R - this
CUT_Y_RANGE     = (0.0, 0.15)     # internal cut: ys within this range

# Polar bins
R_BINS     = np.concatenate(([0.0], np.arange(0.09, CORE_R + 0.03, 0.06)))
THETA_STEP = 20.0                 # deg

discrete_range_inc = 0.15  # 15% steps for discrete plots
RES_LABEL = "Residence Time (steps)"

def format_2d_slice_ax(ax, title, xlim, zlim, show_xlabel=True, show_ylabel=True):
    ax.set_title(title, fontsize=15, fontweight='bold', pad=8)
    ax.set_xlabel("X (m)" if show_xlabel else "", fontsize=18, labelpad=10)
    ax.set_ylabel("Z (m)" if show_ylabel else "", fontsize=18, labelpad=10)
    ax.tick_params(axis='both', labelsize=15, pad=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor("#F7F8FA")
    ax.grid(True, linestyle='--', alpha=0.45, color='#CCCCCC', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# ==========================================
# 2. LOAD PASSES & POLAR BINS
# ==========================================
print("Loading pass events...")
events = pd.read_csv(EVENTS_CSV)

ok = events['residence_time'].notna() & events['cross_y'].notna()
y_c = events.loc[ok, 'cross_y'].values
u_c = events.loc[ok, 'cross_u'].values
metric_data = events.loc[ok, 'residence_time'].values
r_data = np.sqrt(y_c**2 + u_c**2)
theta_data = np.mod(np.arctan2(u_c, y_c), 2 * np.pi)
print(f"Completed passes with a cross-section crossing: {ok.sum()} of {len(events)}")

theta_bins = np.deg2rad(np.arange(0, 360 + THETA_STEP / 2, THETA_STEP))
stat_mean, _, _, _ = binned_statistic_2d(
    theta_data, r_data, metric_data, statistic='mean', bins=[theta_bins, R_BINS]
)
counts, _, _, _ = binned_statistic_2d(
    theta_data, r_data, metric_data, statistic='count', bins=[theta_bins, R_BINS]
)
print(f"Polar bins: passes per bin min {int(np.min(counts))}, median {int(np.median(counts))}")
lowest_bin_avg = np.nanmin(stat_mean)
T, R = np.meshgrid(theta_bins, R_BINS)

if MAKE_POLAR_DISCRETE or MAKE_2D_SIDE_DISCRETE:
    norm_stat_mean = stat_mean / lowest_bin_avg
    discrete_edges = [1.0]
    while discrete_edges[-1] <= np.nanmax(norm_stat_mean):
        discrete_edges.append(discrete_edges[-1] * (1.0 + discrete_range_inc))
    discrete_edges = np.array(discrete_edges)
    cmap_base = plt.get_cmap('gist_rainbow', len(discrete_edges) - 1)
    norm = BoundaryNorm(discrete_edges, ncolors=cmap_base.N, clip=True)
    disc_ticks = (discrete_edges[:-1] + discrete_edges[1:]) / 2
    disc_labels = [f"{discrete_edges[i]:.2f} - {discrete_edges[i+1]:.2f}" for i in range(len(discrete_edges) - 1)]

# ==========================================
# 3. POLAR PLOTS (CONTINUOUS & DISCRETE)
# ==========================================
def polar_axes():
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': 'polar'})
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_ylim(0, CORE_R)
    ax.grid(False)
    return fig, ax

if MAKE_POLAR_CONTINUOUS:
    fig_pol, ax_pol = polar_axes()
    # Normalized so the fastest bin (lowest average residence time) = 1.00
    rel = stat_mean / lowest_bin_avg
    pc = ax_pol.pcolormesh(T, R, rel.T, cmap='viridis_r', vmin=1.0, vmax=np.nanmax(rel),
                           edgecolor='white', linewidth=0.25)
    cbar = plt.colorbar(pc, ax=ax_pol, pad=0.1, shrink=0.7, format="%.2f")
    cbar.set_label("Relative Average Residence Time", fontsize=18)
    ax_pol.set_title("Relative Average Residence Time at Cross-Section", va='bottom', fontsize=20)
    print(f"  Polar continuous: 1.00 = {lowest_bin_avg:.0f} steps (fastest bin)")
    out_path = os.path.join(output_folder, f"polar_continuous.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_pol)
    print(f"Saved: {out_path}")

if MAKE_POLAR_DISCRETE:
    fig_disc, ax_disc = polar_axes()
    pc_disc = ax_disc.pcolormesh(T, R, norm_stat_mean.T, cmap=cmap_base, norm=norm,
                                 edgecolor='white', linewidth=0.25)
    cbar = plt.colorbar(pc_disc, ax=ax_disc, pad=0.1, shrink=0.7, ticks=disc_ticks)
    cbar.set_label(f"Normalized Range Multiplier (Step = {int(discrete_range_inc * 100)}%)", fontsize=18)
    cbar.ax.set_yticklabels(disc_labels)
    ax_disc.set_title(f"Discrete {int(discrete_range_inc * 100)}% Range Residence Time", va='bottom', fontsize=20)
    out_path = os.path.join(output_folder, f"polar_discrete.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig_disc)
    print(f"Saved: {out_path}")

# ==========================================
# 4. SNAPSHOT: 2D SIDE VIEWS & 3D (ORIGINAL COORDINATES)
# ==========================================
if any([MAKE_2D_SIDE_CONTINUOUS, MAKE_2D_SIDE_DISCRETE, MAKE_3D_VOLUMETRIC]):
    frames = list_frames()
    want = SNAPSHOT_STEP if SNAPSHOT_STEP is not None else (frames[0][0] + frames[-1][0]) / 2
    snap_step, snap_path = nearest_frame(want, frames)
    print(f"\nSnapshot step {snap_step}")

    df_snap = read_frame(snap_path)
    cur = current_pass_at(snap_step, events, len(df_snap))
    df_snap['residence_time'] = cur['residence_time'].values
    df_snap['norm_res_time'] = df_snap['residence_time'] / lowest_bin_avg

    _, _, in_region, _ = core_masks(df_snap)
    _, yy, _, r, _ = to_cyl_frame(df_snap)
    df_snap['ys'], df_snap['r'] = yy, r

    has_rt = df_snap['residence_time'].notna().values
    print(f"Pebbles in core: {in_region.sum()}; with a completed current pass: "
          f"{(in_region & has_rt).sum()} ({100 * (in_region & has_rt).sum() / max(in_region.sum(), 1):.1f}%)")
    valid = df_snap[in_region & has_rt].copy()

    pad = 0.08
    xlim = (valid['x'].min() - pad, valid['x'].max() + pad)
    zlim = (valid['z'].min() - pad, valid['z'].max() + pad)

    r_inner = CORE_R - SHELL_THICKNESS
    shell_mask = ((valid['r'] >= r_inner) & (valid['ys'] > 0)).values
    cut_mask = ((valid['ys'] >= CUT_Y_RANGE[0]) & (valid['ys'] <= CUT_Y_RANGE[1])).values
    shell_order = np.argsort(valid['y'].values[shell_mask])
    cut_order = np.argsort(-valid['y'].values[cut_mask])

    def side_by_side(color_col, title_prefix, fname, discrete):
        fig, (ax_shell, ax_cut) = plt.subplots(1, 2, figsize=(15, 7), sharey=True, constrained_layout=True)
        kw = dict(cmap=cmap_base, norm=norm) if discrete else dict(cmap='viridis_r')
        sc = ax_shell.scatter(valid['x'].values[shell_mask][shell_order], valid['z'].values[shell_mask][shell_order],
                              c=valid[color_col].values[shell_mask][shell_order], s=25, zorder=2, **kw)
        format_2d_slice_ax(ax_shell, fr"Outer Shell ($r \geq {r_inner:.2f}$ m, $y > 0$)", xlim, zlim)
        ax_cut.scatter(valid['x'].values[cut_mask][cut_order], valid['z'].values[cut_mask][cut_order],
                       c=valid[color_col].values[cut_mask][cut_order], s=18, zorder=2, **kw)
        format_2d_slice_ax(ax_cut, fr"Internal View (${CUT_Y_RANGE[0]:g} \leq y \leq {CUT_Y_RANGE[1]:g}$ m)",
                           xlim, zlim, show_ylabel=False)
        if discrete:
            cbar = fig.colorbar(sc, ax=[ax_shell, ax_cut], shrink=0.88, pad=0.02, ticks=disc_ticks)
            cbar.set_label(f"Normalized Range Multiplier (Step = {int(discrete_range_inc * 100)}%)", fontsize=18)
            cbar.ax.set_yticklabels(disc_labels)
        else:
            cbar = fig.colorbar(sc, ax=[ax_shell, ax_cut], shrink=0.88, pad=0.02)
            cbar.set_label(RES_LABEL, fontsize=18)
        fig.suptitle(f"{title_prefix} (Step {snap_step})", fontsize=18, fontweight="bold")
        out_path = os.path.join(output_folder, f"{fname}_step{snap_step}.{SAVE_FORMAT}")
        plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved: {out_path}")

    if MAKE_2D_SIDE_CONTINUOUS:
        side_by_side('residence_time', "Residence Time", "2d_side_continuous", discrete=False)
    if MAKE_2D_SIDE_DISCRETE:
        side_by_side('norm_res_time', "Discrete Ranges", "2d_side_discrete", discrete=True)

    if MAKE_3D_VOLUMETRIC:
        fig_3d = plt.figure(figsize=(13, 10))
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        sc_3d = ax_3d.scatter(valid['x'], valid['y'], valid['z'], c=valid['residence_time'],
                              cmap='viridis_r', s=6, alpha=0.6, edgecolors='none')
        ax_3d.set_xlabel("X (m)", fontsize=16, labelpad=16)
        ax_3d.set_ylabel("Y (m)", fontsize=16, labelpad=18)
        ax_3d.set_zlabel("Z (m)", fontsize=16, labelpad=16)
        ax_3d.yaxis.set_major_locator(MaxNLocator(nbins=5, prune='both'))
        ax_3d.tick_params(axis='y', labelsize=14, pad=8)
        ax_3d.tick_params(axis='x', labelsize=14, pad=6)
        ax_3d.tick_params(axis='z', labelsize=14, pad=6)
        if VOLUMETRIC_VIEW.lower() == 'front':
            ax_3d.view_init(elev=20, azim=135); view_label = "Front View"
        else:
            ax_3d.view_init(elev=20, azim=-45); view_label = "Back View"
        ax_3d.set_box_aspect([np.ptp(valid['x']), np.ptp(valid['y']), np.ptp(valid['z'])])
        ax_3d.set_title(f"Core Residence Times ({view_label}, Step {snap_step})", fontsize=20, pad=20)
        cbar = plt.colorbar(sc_3d, ax=ax_3d, pad=0.08, shrink=0.7)
        cbar.set_label(RES_LABEL, fontsize=16)
        out_path = os.path.join(output_folder, f"3d_volumetric_{VOLUMETRIC_VIEW.lower()}_step{snap_step}.{SAVE_FORMAT}")
        plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches='tight')
        plt.close(fig_3d)
        print(f"Saved: {out_path}")

print("\nScript 2 Complete.")