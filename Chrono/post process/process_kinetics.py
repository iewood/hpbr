# 1_process_kinematics.py  (recycling version, plane-defined boundaries, parallel reading)
# Scans every Chrono DEM frame once and logs every pass a pebble makes through the
# core (pebbles are recycled to the top, so one pebble ID can pass many times).
# Geometry, paths and file reading come from pbr_common.py (same folder).
#
# Outputs (in output_folder):
#   pass_events.csv       one row per completed pass: pebble_id, pass_number,
#                         entry_step, exit_step, residence_time, started_in_core,
#                         cross_y, cross_u, cross_r, cross_phi_deg  (where the pass
#                         crossed CROSS_PLANE, relative to the cylinder axis; NaN if not seen)
#   open_passes.csv       same columns, for passes still in progress at the end of the run
#   pebble_summary.csv    one row per pebble: started_in_core, first_exit_step,
#                         n_exits, in_core_at_end
#   exits_per_frame.csv   step, exits_this_frame, cumulative_exits, cores_exited
#   summary_stats.txt
#   Plot 1: first frame, original-core pebbles still unexited at the cutoff highlighted
#   Plot 2: the same pebbles shown at the cutoff frame
#
# The cutoff is either the frame where CORES_TO_EXIT cores' worth of pebbles have
# exited, or the last available file (CORES_TO_EXIT = "end").
# Set REUSE_SCAN = True to skip the long scan and only redo the plots.

import os
import time
import multiprocessing as mp
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for HPC

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from pbr_common import (
    output_folder, EVENTS_CSV, PEBBLE_CSV, FRAMES_CSV, OPEN_CSV,
    TOP_PLANE, EXIT_PLANE, CROSS_PLANE, CORE_R, HAVE_PYARROW,
    height_above, core_masks, to_cyl_frame, plane_line_xz,
    list_frames, read_frame,
)

# ==========================================
# 1. SCRIPT SETTINGS
# ==========================================
REUSE_SCAN = True      # True: load the CSVs from a previous run, skip the scan, redo plots only

CORES_TO_EXIT = "end"   # a number (e.g. 1.2) OR the string "end" for the last available file
MAKE_ORIGINAL_CORE_PLOT = True   # One figure: original-core pebbles not exited by the cutoff,
                                 # shown at the first frame (left) and the cutoff frame (right)
MAKE_STREAMLINE_PLOT = True      # Random pebble paths (one full pass each) over the bed
N_STREAMLINES        = 150       # number of paths drawn
STREAM_SEED          = 0         # change to draw a different random set
STREAM_SNAPSHOT      = None      # background frame for the bed scatter; None = middle of run
STREAM_EXTEND        = 0.5       # m: follow each path this far into the inlet (above TOP) and outlet (below EXIT)
SHOW_BOUNDARY_LINES = True  # Draw the top/exit planes (dashed) and cross-section (dotted)

SAVE_DPI = 300
SAVE_FORMAT = "png"

FONT_TITLE  = 20
FONT_LABEL  = 18
FONT_TICKS  = 16
FONT_LEGEND = 16

START_STEP = 0         # first frame to use (also the "original core" frame)
END_STEP   = None      # None = last available file

PLOT_MARGIN = 0.15     # m along the axis beyond the top/exit planes still shown in plots

# Recycling detection: an upward jump along the axis larger than this (m) between
# consecutive frames also counts as an exit. None to disable.
RECYCLE_JUMP = 0.5

# Parallel reading: defaults to the CPUs SLURM gave the job, else all CPUs. 1 = serial.
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

summary_txt = os.path.join(output_folder, "summary_stats.txt")
stream_npz  = os.path.join(output_folder, "streamlines.npz")   # saved paths, reused with REUSE_SCAN

STREAM_IDS = None   # pebble IDs whose positions are recorded every frame (set before the scan)

# ==========================================
# WORKER (runs in parallel processes)
# ==========================================
def frame_worker(path):
    """Read one frame and reduce it to what the scan needs."""
    df = read_frame(path)
    _, h_exit, in_region, _ = core_masks(df)
    h_cross = height_above(df, CROSS_PLANE)
    _, yy, u, _, _ = to_cyl_frame(df)
    f4 = np.float32
    xyz = None
    if STREAM_IDS is not None and len(df) > STREAM_IDS.max():
        xyz = df[["x", "y", "z"]].values[STREAM_IDS].astype(f4)
    return len(df), h_exit.astype(f4), in_region, h_cross.astype(f4), yy.astype(f4), u.astype(f4), xyz

# ==========================================
# PLOT HELPERS (ORIGINAL COORDINATES)
# ==========================================
def visible_mask(df):
    h_top, h_exit, _, _ = core_masks(df)
    return (h_top <= PLOT_MARGIN) & (h_exit >= -PLOT_MARGIN)


def format_side_ax(ax, xlim, zlim, title_str=None):
    ax.set_xlabel("X (m)", fontsize=FONT_LABEL, labelpad=24)
    ax.set_zlabel("Z (m)", fontsize=FONT_LABEL, labelpad=24)
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.yaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.tick_params(axis="x", labelsize=FONT_TICKS, pad=8)
    ax.tick_params(axis="z", labelsize=FONT_TICKS, pad=8)
    ax.set_xlim(*xlim)
    ax.set_zlim(*zlim)
    ax.set_aspect("equal")
    ax.view_init(elev=0, azim=-90)
    if title_str:
        ax.set_title(title_str, fontsize=FONT_TITLE, pad=20)


def draw_highlight(ax, df_pos, highlight_mask, title, label_red, label_grey, xlim, zlim):
    """Side view (x-z) of one frame in original coordinates, highlight_mask in red."""
    vis = visible_mask(df_pos)
    red  = df_pos[vis & highlight_mask]
    grey = df_pos[vis & ~highlight_mask]

    if not grey.empty:
        ax.scatter(grey["x"], grey["y"], grey["z"], c="dimgray", s=7,
                   alpha=0.35, depthshade=False, edgecolors="none", label=label_grey)
    if not red.empty:
        ax.scatter(red["x"], red["y"], red["z"], c="#D32F2F", s=16,
                   alpha=1.0, edgecolors="black", linewidths=0.25, label=label_red)
    else:
        ax.scatter([], [], [], c="#D32F2F", s=16, label=f"{label_red} (none)")

    if SHOW_BOUNDARY_LINES:
        y_front = df_pos.loc[vis, "y"].min() if vis.any() else 0.0
        for plane, style in ((TOP_PLANE, "k--"), (CROSS_PLANE, "k:"), (EXIT_PLANE, "k--")):
            xs, zs = plane_line_xz(plane, xlim, zlim)   # clipped: 3D axes don't clip lines
            if xs.size:
                ax.plot(xs, np.full(xs.size, y_front), zs, style, linewidth=2.0)
            ax.scatter(*plane["point"], c="k", marker="x", s=60)

    format_side_ax(ax, xlim, zlim, title_str=title)

# ==========================================
# 2. FIND FRAMES & CHECK GEOMETRY
# ==========================================
frames = list_frames(START_STEP, END_STEP)
if not frames:
    raise SystemExit("No frame files found; check input_folder / FILE_PATTERN in pbr_common.py")
frame_steps = np.array([s for s, _ in frames])
frame_paths = dict(frames)
first_step, last_step = frame_steps[0], frame_steps[-1]
print(f"Found {len(frames)} frames: step {first_step} to {last_step}")

core_length = np.dot(np.subtract(TOP_PLANE["point"], EXIT_PLANE["point"]), TOP_PLANE["normal"])
print(f"Top plane to exit plane (along UP): {core_length:.3f} m  (cylinder diameter {2 * CORE_R:.3f} m)")
if core_length <= 0:
    raise SystemExit("TOP_PLANE is not above EXIT_PLANE; check the points / THETA_DEG in pbr_common.py.")

# ==========================================
# 3. SCAN ALL FRAMES (PER-PASS EVENT TRACKING)
# ==========================================
if REUSE_SCAN and all(os.path.exists(f) for f in (EVENTS_CSV, PEBBLE_CSV, FRAMES_CSV)):
    print("REUSE_SCAN = True: loading previous scan results.")
    df_events = pd.read_csv(EVENTS_CSV)
    df_pebbles = pd.read_csv(PEBBLE_CSV)
    df_frames = pd.read_csv(FRAMES_CSV)
    started_in_core = df_pebbles["started_in_core"].values.astype(bool)
    first_exit_step = df_pebbles["first_exit_step"].values
    count_in_core_at_start = int(started_in_core.sum())
else:
    num_pebbles = len(read_frame(frame_paths[first_step]))

    in_core         = np.zeros(num_pebbles, dtype=bool)
    entry_step      = np.full(num_pebbles, np.nan)   # entry of current pass (NaN = started in core)
    pass_number     = np.zeros(num_pebbles, dtype=int)
    first_exit_step = np.full(num_pebbles, np.nan)
    cur_cross_y     = np.full(num_pebbles, np.nan)   # cross-section crossing of the current pass
    cur_cross_u     = np.full(num_pebbles, np.nan)
    started_in_core = None
    prev_h = prev_hc = prev_y = prev_u = None

    ev = {k: [] for k in ("id", "pass", "entry", "exit", "cy", "cu")}
    frame_exit_counts = []

    print(f"Scanning frames for entries, exits, recycles and cross-section crossings "
          f"({N_WORKERS} worker(s), {'pyarrow' if HAVE_PYARROW else 'pandas'} reader)...")
    t_start = time.time()

    # Candidate pebbles for streamlines: more than needed, since some won't finish a full pass
    if MAKE_STREAMLINE_PLOT:
        rng = np.random.default_rng(STREAM_SEED)
        STREAM_IDS = np.sort(rng.choice(num_pebbles, size=min(num_pebbles, 4 * N_STREAMLINES), replace=False))
        stream_pos = np.full((len(frames), len(STREAM_IDS), 3), np.nan, dtype=np.float32)

    paths = [p for _, p in frames]
    if N_WORKERS > 1:
        pool = mp.get_context("fork").Pool(N_WORKERS)   # fork: workers inherit settings
        results = pool.imap(frame_worker, paths, chunksize=4)   # ordered, streamed
    else:
        pool = None
        results = map(frame_worker, paths)

    for i, ((step, path), res) in enumerate(zip(frames, results)):
        n_rows, h_exit, in_region, h_cross, yy, u, xyz = res
        if xyz is not None:
            stream_pos[i] = xyz
        if n_rows != num_pebbles:
            print(f"  WARNING: {os.path.basename(path)} has {n_rows} rows (expected {num_pebbles}); skipped")
            frame_exit_counts.append(0)
            continue

        if prev_h is None:   # first frame
            started_in_core = in_region.copy()
            in_core[:] = in_region
            prev_h, prev_hc, prev_y, prev_u = h_exit, h_cross, yy, u
            frame_exit_counts.append(0)
            print(f"  Step {step}: {in_region.sum()} of {num_pebbles} pebbles inside the core region")
            continue

        # --- Cross-section crossings (first one in the current pass, either direction).
        # Position is interpolated between the frames on either side of the plane.
        crossed = in_core & np.isnan(cur_cross_y) & ((prev_hc < 0) != (h_cross < 0))
        if crossed.any():
            f = prev_hc[crossed] / (prev_hc[crossed] - h_cross[crossed])
            cur_cross_y[crossed] = prev_y[crossed] + f * (yy[crossed] - prev_y[crossed])
            cur_cross_u[crossed] = prev_u[crossed] + f * (u[crossed] - prev_u[crossed])

        # --- Exits: seen below the exit plane, or jumped back up the axis between frames
        below = h_exit < 0
        jumped = (h_exit - prev_h) > RECYCLE_JUMP if RECYCLE_JUMP is not None else False
        idx = np.flatnonzero(in_core & (below | jumped))
        if idx.size:
            ev["id"].append(idx)
            ev["pass"].append(pass_number[idx].copy())
            ev["entry"].append(entry_step[idx].copy())
            ev["exit"].append(np.full(idx.size, step))
            ev["cy"].append(cur_cross_y[idx].copy())
            ev["cu"].append(cur_cross_u[idx].copy())
            first_exit_step[idx] = np.where(np.isnan(first_exit_step[idx]), step, first_exit_step[idx])
            pass_number[idx] += 1
            in_core[idx] = False
            entry_step[idx] = np.nan
            cur_cross_y[idx] = np.nan
            cur_cross_u[idx] = np.nan
        frame_exit_counts.append(idx.size)

        # --- Entries: not in core and now inside the core region
        enter_now = ~in_core & in_region
        entry_step[enter_now] = step
        in_core[enter_now] = True

        prev_h, prev_hc, prev_y, prev_u = h_exit, h_cross, yy, u

        if i % 500 == 0:
            el = time.time() - t_start
            print(f"  frame {i}/{len(frames)} (step {step}): {np.sum(frame_exit_counts)} exits, "
                  f"{el:.0f} s elapsed, ~{el / i * (len(frames) - i):.0f} s left")

    if pool is not None:
        pool.close()
        pool.join()
    print(f"Scan finished in {time.time() - t_start:.1f} s")

    count_in_core_at_start = int(started_in_core.sum())

    # ---- Pass events table
    cols = ["pebble_id", "pass_number", "entry_step", "exit_step", "cross_y", "cross_u"]
    if ev["id"]:
        df_events = pd.DataFrame(dict(zip(cols, (np.concatenate(ev[k]) for k in
                                                 ("id", "pass", "entry", "exit", "cy", "cu")))))
    else:
        df_events = pd.DataFrame(columns=cols)
    df_events["residence_time"] = df_events["exit_step"] - df_events["entry_step"]  # NaN if started in core
    df_events["started_in_core"] = df_events["entry_step"].isna()
    df_events["cross_r"] = np.sqrt(df_events["cross_y"]**2 + df_events["cross_u"]**2)
    df_events["cross_phi_deg"] = np.degrees(np.mod(np.arctan2(df_events["cross_u"], df_events["cross_y"]), 2 * np.pi))
    df_events = df_events[["pebble_id", "pass_number", "entry_step", "exit_step", "residence_time",
                           "started_in_core", "cross_y", "cross_u", "cross_r", "cross_phi_deg"]]
    df_events.sort_values(["exit_step", "pebble_id"], inplace=True)
    df_events.to_csv(EVENTS_CSV, index=False)

    # ---- Passes still in progress at the end of the run (no exit yet). Saved separately so
    # zoning can use their cross-section crossing even though they have no residence time.
    oi = np.flatnonzero(in_core)
    df_open = pd.DataFrame({
        "pebble_id":       oi,
        "pass_number":     pass_number[oi],
        "entry_step":      entry_step[oi],
        "exit_step":       np.nan,
        "residence_time":  np.nan,
        "started_in_core": np.isnan(entry_step[oi]),
        "cross_y":         cur_cross_y[oi],
        "cross_u":         cur_cross_u[oi],
    })
    df_open["cross_r"] = np.sqrt(df_open["cross_y"]**2 + df_open["cross_u"]**2)
    df_open["cross_phi_deg"] = np.degrees(np.mod(np.arctan2(df_open["cross_u"], df_open["cross_y"]), 2 * np.pi))
    df_open.to_csv(OPEN_CSV, index=False)

    # ---- Per-pebble table
    n_exits = np.bincount(df_events["pebble_id"].astype(int), minlength=num_pebbles)
    df_pebbles = pd.DataFrame({
        "pebble_id":       np.arange(num_pebbles),
        "started_in_core": started_in_core,
        "first_exit_step": first_exit_step,
        "n_exits":         n_exits,
        "in_core_at_end":  in_core,
    })
    df_pebbles.to_csv(PEBBLE_CSV, index=False)

    # ---- Per-frame exit counts
    counts = np.array(frame_exit_counts)
    df_frames = pd.DataFrame({
        "step":             frame_steps,
        "exits_this_frame": counts,
        "cumulative_exits": np.cumsum(counts),
        "cores_exited":     np.cumsum(counts) / max(count_in_core_at_start, 1),
    })
    df_frames.to_csv(FRAMES_CSV, index=False)

    # ---- Streamlines: save the sampled pebbles' full position histories; the paths are
    # cut out at plot time, so STREAM_EXTEND / N_STREAMLINES can change with REUSE_SCAN
    if MAKE_STREAMLINE_PLOT:
        np.savez_compressed(stream_npz, ids=STREAM_IDS, pos=stream_pos, steps=frame_steps)
        print(f"Saved position histories of {len(STREAM_IDS)} pebbles: {stream_npz}")

    print(f"Saved: {EVENTS_CSV}\nSaved: {OPEN_CSV}\nSaved: {PEBBLE_CSV}\nSaved: {FRAMES_CSV}")

# ==========================================
# 4. CUTOFF FRAME (N CORES OR END OF FILES)
# ==========================================
cum_exits = df_frames["cumulative_exits"].values
total_cores_available = cum_exits[-1] / max(count_in_core_at_start, 1)

if isinstance(CORES_TO_EXIT, str) and CORES_TO_EXIT.lower() == "end":
    cutoff_step = int(df_frames["step"].iloc[-1])
    cores_reached = total_cores_available
    cutoff_note = f"end of available files: {cores_reached:.2f} cores' worth exited"
else:
    target = int(round(float(CORES_TO_EXIT) * count_in_core_at_start))
    hit = np.flatnonzero(cum_exits >= target)
    if target > 0 and hit.size:
        cutoff_step = int(df_frames["step"].iloc[hit[0]])
        cores_reached = cum_exits[hit[0]] / count_in_core_at_start
        cutoff_note = f"{CORES_TO_EXIT:g} cores' worth reached at step {cutoff_step}"
    else:
        cutoff_step = int(df_frames["step"].iloc[-1])
        cores_reached = total_cores_available
        cutoff_note = (f"{CORES_TO_EXIT:g} cores NOT reached; using last file, "
                       f"{cores_reached:.2f} cores' worth exited")
        print(f"WARNING: {cutoff_note}")

print(f"\nCutoff: {cutoff_note}")

remaining_mask = started_in_core & (np.isnan(first_exit_step) | (first_exit_step > cutoff_step))
cores_label = f"{cores_reached:.2f}"

# ==========================================
# 5. SUMMARY STATS (.TXT)
# ==========================================
res = df_events["residence_time"].dropna().values
has_cross = df_events["cross_y"].notna()
stats_lines = [
    "=== PEBBLE BED RECYCLING SUMMARY STATS ===",
    f"Frames scanned: {len(frame_steps)} (step {first_step} to {last_step})",
    f"Total pebbles tracked: {len(started_in_core)}",
    f"Top plane:  point {TOP_PLANE['point']}",
    f"Cross-section plane: point {CROSS_PLANE['point']}",
    f"Exit plane: point {EXIT_PLANE['point']}",
    f"Top-to-exit plane distance: {core_length:.3f} m",
    f"Original core size (step {first_step}): {count_in_core_at_start}",
    "",
    f"Total exits (all passes): {int(cum_exits[-1])}",
    f"Cores' worth exited by last file: {total_cores_available:.3f}",
    "",
    f"Cutoff: {cutoff_note}",
    f"Original-core pebbles not yet exited at cutoff: {int(remaining_mask.sum())} "
    f"({100 * remaining_mask.sum() / max(count_in_core_at_start, 1):.2f}% of original core)",
    f"Original-core pebbles never exited (whole run): "
    f"{int(np.sum(started_in_core & np.isnan(first_exit_step)))}",
    "",
    f"Complete passes (entry and exit observed): {res.size}",
    f"Mean residence time: {res.mean():.1f} steps" if res.size else "Mean residence time: n/a",
    f"Median residence time: {np.median(res):.1f} steps" if res.size else "Median residence time: n/a",
    f"Max residence time: {res.max():.0f} steps" if res.size else "Max residence time: n/a",
    "",
    f"Passes with a recorded cross-section crossing: {int(has_cross.sum())} of {len(df_events)}",
    f"Complete passes with a crossing: {int((has_cross & df_events['residence_time'].notna()).sum())}",
]
# Geometry check: crossings should fill a disc of radius CORE_R centered on the axis.
# Uses the extent of the crossings (not the mean, which is weighted by local flow speed).
if has_cross.any():
    cy, cu, cr = (df_events.loc[has_cross, c].values for c in ("cross_y", "cross_u", "cross_r"))
    y_lo, y_hi = np.percentile(cy, [0.5, 99.5])
    u_lo, u_hi = np.percentile(cu, [0.5, 99.5])
    yc, uc = (y_lo + y_hi) / 2, (u_lo + u_hi) / 2
    stats_lines += [
        f"Crossing extent: y {y_lo:+.3f} to {y_hi:+.3f}, u {u_lo:+.3f} to {u_hi:+.3f} m "
        f"(center {yc:+.3f}, {uc:+.3f}; should be near 0, 0)",
        f"Crossing radius 99.5th pct: {np.percentile(cr, 99.5):.3f} m  (CORE_R = {CORE_R})",
    ]
    if abs(yc) > 0.05 or abs(uc) > 0.05 or np.percentile(cr, 99.5) > CORE_R + 0.05:
        stats_lines.append("WARNING: crossings are off-center or outside CORE_R; check AXIS_POINT, "
                           "THETA_DEG and CORE_R in pbr_common.py")
with open(summary_txt, "w") as f:
    f.write("\n".join(stats_lines) + "\n")
print("\n".join(stats_lines))
print(f"Saved: {summary_txt}")

# ==========================================
# 6. PLOTS (ORIGINAL COORDINATES)
# ==========================================
tag = "end" if isinstance(CORES_TO_EXIT, str) else str(CORES_TO_EXIT).replace(".", "p") + "cores"
red_label = "Original Core"

if MAKE_ORIGINAL_CORE_PLOT:
    df_first = read_frame(frame_paths[first_step])
    df_cut = read_frame(frame_paths[cutoff_step])

    # Shared limits so the two panels line up
    vis_all = pd.concat([df_first[visible_mask(df_first)], df_cut[visible_mask(df_cut)]])
    pad = 0.1
    xlim = (vis_all["x"].min() - pad, vis_all["x"].max() + pad)
    zlim = (vis_all["z"].min() - pad, vis_all["z"].max() + pad)

    fig = plt.figure(figsize=(20, 9))
    # 3D axes carry a lot of empty margin; place them explicitly so the panels sit close
    ax0 = fig.add_axes([0.00, 0.0, 0.52, 0.86], projection="3d")
    ax1 = fig.add_axes([0.48, 0.0, 0.52, 0.86], projection="3d")
    draw_highlight(ax0, df_first, remaining_mask, f"Step {first_step} (start)",
                   red_label, "Circulating Core", xlim, zlim)
    draw_highlight(ax1, df_cut, remaining_mask, f"Step {cutoff_step} (cutoff)",
                   red_label, "Circulating Core", xlim, zlim)
    fig.suptitle(f"Original Core Remaining After {cores_label} Cores Exit "
                 f"({int(remaining_mask.sum())} pebbles)", fontsize=FONT_TITLE + 2, y=0.99)
    # One shared legend for both panels
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([0], [0], marker="o", ls="None", mfc="#D32F2F", mec="black", mew=0.4, ms=10, label="Original Core"),
        Line2D([0], [0], marker="o", ls="None", mfc="dimgray", mec="none", ms=10, label="Circulating Core")],
        loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=FONT_LEGEND,
        framealpha=0.92, edgecolor="silver")

    out_path = os.path.join(output_folder, f"original_core_{tag}_steps{first_step}_{cutoff_step}.{SAVE_FORMAT}")
    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"Saved: {out_path}")

if MAKE_STREAMLINE_PLOT:
    if not os.path.exists(stream_npz):
        print("Streamlines not found: rerun with REUSE_SCAN = False to record them.")
    else:
        dat = np.load(stream_npz)
        sids, spos, ssteps = dat["ids"], dat["pos"], dat["steps"]
        col = {pid: k for k, pid in enumerate(sids)}

        def plane_h(pts, plane):
            return (pts - np.asarray(plane["point"])) @ np.asarray(plane["normal"])

        # One complete recycled pass per pebble (entered, crossed the cross-section, exited)
        cand = df_events[df_events["pebble_id"].isin(sids)
                         & df_events["residence_time"].notna() & df_events["cross_y"].notna()]
        cand = cand.sort_values("pass_number").drop_duplicates("pebble_id")
        cand = cand.sample(n=min(N_STREAMLINES, len(cand)), random_state=STREAM_SEED)

        lines, rts = [], []
        for row in cand.itertuples():
            P = spos[:, col[row.pebble_id]].astype(float)
            i0 = int(np.searchsorted(ssteps, row.entry_step))
            i1 = int(np.searchsorted(ssteps, row.exit_step))
            # back into the inlet: earlier frames while within STREAM_EXTEND above the top plane
            while i0 > 0 and not np.isnan(P[i0 - 1]).any():
                h = plane_h(P[i0 - 1], TOP_PLANE)
                if h < 0 or h > STREAM_EXTEND:
                    break
                i0 -= 1
            # on into the outlet: later frames while within STREAM_EXTEND below the exit plane
            while i1 < len(ssteps) - 1 and not np.isnan(P[i1 + 1]).any():
                h = plane_h(P[i1 + 1], EXIT_PLANE)
                if h > 0 or h < -STREAM_EXTEND:
                    break
                i1 += 1
            pts = P[i0:i1 + 1]
            # trim the exit frame itself if it is a recycle jump back to the top
            if len(pts) > 1 and plane_h(pts[-1], EXIT_PLANE) > 0:
                pts = pts[:-1]
            pts = pts[~np.isnan(pts).any(axis=1)]
            if len(pts) > 1:
                lines.append(pts)
                rts.append(row.residence_time)
        rts = np.array(rts)

        snap = STREAM_SNAPSHOT if STREAM_SNAPSHOT is not None else (first_step + last_step) / 2
        snap_step = int(frame_steps[np.argmin(np.abs(frame_steps - snap))])
        df_bg = read_frame(frame_paths[snap_step])
        h_t, h_e, _, _ = core_masks(df_bg)
        bg = df_bg[(h_t <= STREAM_EXTEND) & (h_e >= -STREAM_EXTEND)]

        fig, ax = plt.subplots(figsize=(13, 9))
        ax.scatter(bg["x"], bg["z"], s=7, c="dimgray", alpha=0.35, edgecolors="none", zorder=1)
        rel = rts / rts.min() if len(rts) else rts
        cmap = plt.get_cmap("viridis_r")
        norm = matplotlib.colors.Normalize(vmin=1.0, vmax=rel.max() if len(rel) else 1.0)
        for k in np.argsort(-rel):           # slowest first, so fast paths sit on top
            pts = lines[k]
            ax.plot(pts[:, 0], pts[:, 2], color=cmap(norm(rel[k])), lw=1.1, alpha=0.9, zorder=2)
        if SHOW_BOUNDARY_LINES:
            pad = 0.1
            xl = (bg["x"].min() - pad, bg["x"].max() + pad)
            zl = (bg["z"].min() - pad, bg["z"].max() + pad)
            for plane, style in ((TOP_PLANE, "k--"), (CROSS_PLANE, "k:"), (EXIT_PLANE, "k--")):
                xs, zs = plane_line_xz(plane, xl, zl)
                ax.plot(xs, zs, style, lw=1.5, zorder=0)
            ax.set_xlim(*xl); ax.set_ylim(*zl)
        allp = np.concatenate(lines) if lines else np.zeros((0, 3))
        if len(allp):
            pad = 0.1
            ax.set_xlim(min(ax.get_xlim()[0], allp[:, 0].min() - pad), max(ax.get_xlim()[1], allp[:, 0].max() + pad))
            ax.set_ylim(min(ax.get_ylim()[0], allp[:, 2].min() - pad), max(ax.get_ylim()[1], allp[:, 2].max() + pad))
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, shrink=0.8, pad=0.02, format="%.2f")
        cb.set_label("Relative Residence Time of Pass (fastest shown = 1.00)", fontsize=FONT_LABEL - 2)
        cb.ax.tick_params(labelsize=FONT_TICKS - 2)
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.45, color="#BBBBBB", zorder=0)
        ax.set_xlabel("X (m)", fontsize=FONT_LABEL)
        ax.set_ylabel("Z (m)", fontsize=FONT_LABEL)
        ax.tick_params(labelsize=FONT_TICKS)
        ax.set_title(f"{len(lines)} Random Pebble Paths, one full pass each, followed "
                     f"{STREAM_EXTEND:g} m into inlet and outlet\n"
                     f"Background: step {snap_step}", fontsize=FONT_TITLE - 2)
        out_path = os.path.join(output_folder, f"streamlines_{len(lines)}.{SAVE_FORMAT}")
        plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

print("\nScript 1 Complete.")