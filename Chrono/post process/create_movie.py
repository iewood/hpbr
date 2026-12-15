#!/usr/bin/env python3
"""
Render a pebble-flow movie from Chrono::DEM CSV output on an HPC node.
No display, GPU or ParaView needed: only numpy, pandas (optional) and matplotlib.

    python make_movie.py                     # uses the SETTINGS below
    python make_movie.py /path/to/csv_dir    # override DATA_DIR

Each CSV: header row "x, y, z, absv", then one pebble per row.
Files named like step105010.csv (the number is the simulation step).
Frames go to OUT_DIR as PNGs, then are stitched into MOVIE with ffmpeg.
Re-running skips frames that already exist, so an interrupted job can resume.
(Change any view/colour setting -> use a new OUT_DIR or delete the old frames.)
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import time

# ============================ SETTINGS ====================================
DATA_DIR = "../Output/cycle_core"              # folder containing the CSV files
FILE_GLOB = "step*.csv"          # which files to read
STEP_REGEX = r"step(\d+)"        # how to pull the step number from the name
OUT_DIR = "frames"               # PNG frames are written here
MOVIE = "cycling_core.mp4"            # final video (set to None to skip ffmpeg)
FPS = 30                         # playback frame rate of the video

RADIUS = 0.03                    # pebble RADIUS [m] (use diameter/2 if 0.03 is the diameter)

# ---- which steps become frames ----
STEP_MIN = None                  # first step to include (None = from the start)
STEP_MAX = None                  # last step to include  (None = to the end)
MIN_STEP_GAP = 0                 # keep a file only if it is >= this many steps after the
                                 # previous kept one. 0 = every file. Outputs every 20 steps
                                 # + MIN_STEP_GAP=100 -> every 5th output, at an even pace.
SECONDS_PER_STEP = None          # e.g. 0.01 -> frames labelled "t = ... s"; None = step number

# ---- view ----
VIEW = "slice"                   # "slice": thin slab through the vessel (interior flow)
                                 # "side":  every pebble, flat side view (outer surface)
                                 # "3d":    every pebble, tilted 3D view with depth shading
HORIZ, VERT, DEPTH = "x", "z", "y"   # for slice/side: screen-horizontal, screen-vertical,
                                     # viewing direction. z = vessel's vertical axis.
SLAB_CENTER = 0.0                # slice: plane position along DEPTH [m]
SLAB_HALF_WIDTH = RADIUS         # slice: keep pebbles whose CENTRE is within +/- this of the
                                 # plane, i.e. a slab 2*SLAB_HALF_WIDTH thick (default 1 diameter)

AZIM = 30.0                      # 3d: camera angle around the vertical axis [deg]
ELEV = 20.0                      # 3d: camera angle above horizontal [deg]
CUTAWAY = True                   # 3d: remove the half of the vessel nearest the camera so the
                                 # cut face shows the interior (False = whole vessel)
DEPTH_SHADING = True             # side/3d: darken pebbles further from the camera (3D cue)

# ---- colour ----
COLOR_BY_VELOCITY = False        # True: colour by absv with a colour bar. False: one colour.
SINGLE_COLOR = "#596c99"         # used when COLOR_BY_VELOCITY = False (any matplotlib colour)
VMIN, VMAX = 0.0, None           # absv colour range [m/s]; None = 99th percentile of sampled frames
CMAP = "turbo"

# ---- layout ----
H_LIM = None                     # (min, max) horizontal axis; None = auto (see LIMIT_SAMPLES)
V_LIM = None                     # (min, max) vertical axis;   None = auto
LIMIT_SAMPLES = 40               # auto limits are taken from this many files spread across
                                 # the whole run (first and last included), so pebbles that
                                 # rise above the initial bed are not cut off
FIG_HEIGHT_IN = 9                # figure height in inches (width follows the vessel's shape)
DPI = 120
EDGE_WIDTH = 0.15                # outline on each pebble (0 for none)
SHOW_AXES = True                 # axis ticks and labels in metres

NPROC = None                     # worker processes; None = SLURM_CPUS_PER_TASK or all cores
# ==========================================================================

import matplotlib
matplotlib.use("Agg")            # off-screen rendering
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import EllipseCollection
from matplotlib.colors import Normalize, to_rgb
import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None


def load(path):
    """Return dict of column arrays; tolerant of spaces after the commas."""
    if pd is not None:
        df = pd.read_csv(path, skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        return {c: df[c].to_numpy(float) for c in ("x", "y", "z", "absv")}
    with open(path) as f:
        names = [c.strip() for c in f.readline().split(",")]
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {c: a[:, names.index(c)] for c in ("x", "y", "z", "absv")}


def select_files(data_dir):
    rx = re.compile(STEP_REGEX)
    items = []
    for p in glob.glob(os.path.join(data_dir, FILE_GLOB)):
        m = rx.search(os.path.basename(p))
        if m:
            items.append((int(m.group(1)), p))
    items.sort()
    kept, last = [], None
    for step, p in items:
        if STEP_MIN is not None and step < STEP_MIN:
            continue
        if STEP_MAX is not None and step > STEP_MAX:
            continue
        if last is None or step - last >= MIN_STEP_GAP:
            kept.append((step, p))
            last = step
    return kept


def project(d, centre):
    """
    Screen coordinates for one frame.
    Returns h, v (screen position, metres), depth (larger = nearer the camera), absv,
    already filtered for the chosen view and sorted far-to-near for drawing.
    """
    if VIEW == "3d":
        x, y, z = d["x"] - centre[0], d["y"] - centre[1], d["z"]
        a, e = np.radians(AZIM), np.radians(ELEV)
        toward = np.cos(a) * x + np.sin(a) * y          # horizontal distance toward camera
        h = -np.sin(a) * x + np.cos(a) * y
        v = z * np.cos(e) - toward * np.sin(e)
        depth = toward * np.cos(e) + z * np.sin(e)
        s = d["absv"]
        if CUTAWAY:
            m = toward <= 0.0                            # keep the far half only
            h, v, depth, s = h[m], v[m], depth[m], s[m]
    else:
        h, v, s = d[HORIZ], d[VERT], d["absv"]
        depth = -d[DEPTH]                                # camera looks along +DEPTH
        if VIEW == "slice":
            m = np.abs(d[DEPTH] - SLAB_CENTER) <= SLAB_HALF_WIDTH
            h, v, depth, s = h[m], v[m], depth[m], s[m]
    order = np.argsort(depth)                            # far first, near drawn on top
    return h[order], v[order], depth[order], s[order]


def render(job):
    i, step, path, cfg = job
    out = os.path.join(OUT_DIR, f"frame_{i:05d}.png")
    if os.path.exists(out):
        return
    h, v, depth, s = project(load(path), cfg["centre"])

    # face colours
    norm = Normalize(cfg["vmin"], cfg["vmax"])
    if COLOR_BY_VELOCITY:
        rgb = plt.get_cmap(CMAP)(norm(s))[:, :3]
    else:
        rgb = np.tile(to_rgb(SINGLE_COLOR), (h.size, 1))
    if DEPTH_SHADING and VIEW != "slice" and h.size:
        lo, hi = cfg["depth_range"]
        t = np.clip((depth - lo) / max(hi - lo, 1e-12), 0, 1)
        rgb = rgb * (0.35 + 0.65 * t)[:, None]           # far pebbles darker

    fig = plt.figure(figsize=cfg["figsize"], dpi=DPI)
    ax = fig.add_axes(cfg["ax_rect"])
    # Circle size: widths/heights are the pebble DIAMETER (2*RADIUS) in data units
    # (units="xy"), so every circle is exactly pebble-sized on the metre axes,
    # independent of figure size or DPI.
    diam = np.full(h.size, 2 * RADIUS)
    ec = EllipseCollection(
        diam, diam, np.zeros(h.size), units="xy",
        offsets=np.column_stack([h, v]), offset_transform=ax.transData,
        facecolors=rgb, edgecolors="k", linewidths=EDGE_WIDTH,
    )
    ax.add_collection(ec)
    ax.set_xlim(*cfg["hlim"])
    ax.set_ylim(*cfg["vlim"])
    ax.set_aspect("equal", adjustable="box")
    if SHOW_AXES and VIEW != "3d":
        ax.set_xlabel(f"{HORIZ} [m]")
        ax.set_ylabel(f"{VERT} [m]")
    elif VIEW == "3d" or not SHOW_AXES:
        ax.set_axis_off()
    label = (f"t = {step * SECONDS_PER_STEP:.2f} s" if SECONDS_PER_STEP
             else f"step {step}")
    ax.set_title(label, fontsize=11)
    if COLOR_BY_VELOCITY:
        cax = fig.add_axes([0.84, 0.15, 0.03, 0.70])
        fig.colorbar(ScalarMappable(norm, CMAP), cax=cax, label="|v| [m/s]")
    # No bbox_inches="tight": every frame must have identical pixel size for ffmpeg.
    tmp = out + ".tmp.png"
    fig.savefig(tmp, dpi=DPI)
    plt.close(fig)
    os.replace(tmp, out)  # atomic, so a killed job never leaves a half-written frame


def setup(files):
    """Fixed axis limits, colour range and depth range, sampled across the whole run."""
    n = min(LIMIT_SAMPLES, len(files))
    idx = np.unique(np.linspace(0, len(files) - 1, n).round().astype(int))
    samples = [load(files[k][1]) for k in idx]

    allx = np.concatenate([d["x"] for d in samples])
    ally = np.concatenate([d["y"] for d in samples])
    centre = (0.5 * (allx.min() + allx.max()), 0.5 * (ally.min() + ally.max()))

    H, V, D, S = [], [], [], []
    for d in samples:
        h, v, dep, s = project(d, centre)
        H.append(h); V.append(v); D.append(dep); S.append(s)
    H, V, D, S = (np.concatenate(a) for a in (H, V, D, S))

    pad = 2 * RADIUS                     # circle radius + a little margin
    hlim = H_LIM or (H.min() - pad, H.max() + pad)
    vlim = V_LIM or (V.min() - pad, V.max() + pad)
    vmin = VMIN if VMIN is not None else float(S.min())
    vmax = VMAX if VMAX is not None else (float(np.percentile(S, 99)) or 1.0)

    # Figure size: axes take ax_w x ax_h of the figure; match the data's aspect ratio
    # so the vessel fills the frame with nothing clipped.
    ax_w = 0.70 if COLOR_BY_VELOCITY else 0.82
    ax_h = 0.88
    aspect = (hlim[1] - hlim[0]) / (vlim[1] - vlim[0])
    width = max(FIG_HEIGHT_IN * ax_h * aspect / ax_w, 4.0)
    left = 0.10 if (SHOW_AXES and VIEW != "3d") else 0.05
    return dict(centre=centre, hlim=hlim, vlim=vlim, vmin=vmin, vmax=vmax,
                depth_range=(float(D.min()), float(D.max())),
                figsize=(width, FIG_HEIGHT_IN), ax_rect=[left, 0.05, ax_w, ax_h])


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # pip install imageio-ffmpeg (bundles an ffmpeg binary)
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    files = select_files(data_dir)
    if not files:
        sys.exit(f"No files matching {FILE_GLOB} with a step number in {data_dir}")
    print(f"{len(files)} frames: step {files[0][0]} -> {files[-1][0]}  (view: {VIEW})")
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = setup(files)
    print(f"screen limits h={tuple(round(x, 3) for x in cfg['hlim'])}, "
          f"v={tuple(round(x, 3) for x in cfg['vlim'])}")
    if COLOR_BY_VELOCITY:
        print(f"colour range {cfg['vmin']:.3g}-{cfg['vmax']:.3g} m/s")

    jobs = [(i, st, p, cfg) for i, (st, p) in enumerate(files)]
    nproc = NPROC or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or os.cpu_count()
    t0 = time.time()
    if nproc > 1:
        from multiprocessing import Pool
        with Pool(nproc) as pool:
            for k, _ in enumerate(pool.imap_unordered(render, jobs, chunksize=4), 1):
                if k % 100 == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)} frames  ({time.time() - t0:.0f} s)", flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            render(j)
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    print(f"frames done in {time.time() - t0:.0f} s with {nproc} processes")

    if MOVIE:
        ff = find_ffmpeg()
        if not ff:
            print("ffmpeg not found: run `pip install imageio-ffmpeg` in this environment and "
                  "re-run (existing frames are kept), or stitch the PNGs elsewhere.")
            return
        cmd = [ff, "-y", "-framerate", str(FPS), "-i", os.path.join(OUT_DIR, "frame_%05d.png"),
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",   # H.264 needs even dimensions
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", MOVIE]
        subprocess.run(cmd, check=True)
        print(f"movie written: {MOVIE} ({os.path.getsize(MOVIE) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()