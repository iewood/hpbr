"""Shared readers for Serpent pebble power files (pebble_geom.inp_powN.m) and the batch CSVs."""
import csv
import glob
import os
import re

import numpy as np

import config as cfg


# ---------- pow files ----------
def list_pow_files(dist_dir: str) -> dict:
    """Returns {step_index: path}, sorted by step index."""
    found = {}
    for f in glob.glob(os.path.join(dist_dir, cfg.POW_GLOB)):
        m = cfg.POW_RE.search(os.path.basename(f))
        if m:
            found[int(m.group(1))] = f
    return dict(sorted(found.items()))


def read_pow_file(path: str):
    """
    Reads a pebble power file in file order (identical order in every batch, since
    cycling only renames universes).
    Returns xyz (N,3) [cm], universes (list[str]), power (N,) [W].
    """
    xyz, uni, pw = [], [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                p = float(parts[5])
            except ValueError:
                continue
            xyz.append((x, y, z))
            uni.append(parts[4])
            pw.append(p)
    return np.asarray(xyz, dtype=float).reshape(-1, 3), uni, np.asarray(pw, dtype=float)


def fuel_mask(universes, power) -> np.ndarray:
    """True for fuelled pebbles: universe matches pebble<ZONE><n> and power > 0."""
    is_fuel = np.fromiter((bool(cfg.FUEL_UNIVERSE_RE.match(u)) for u in universes),
                          dtype=bool, count=len(universes))
    return is_fuel & (power > 0)


# ---------- time ----------
def step_length(n: int) -> float:
    """Length (days) of depletion interval ending at step n (n >= 1)."""
    if n - 1 < len(cfg.TIME_STEPS):
        return cfg.TIME_STEPS[n - 1]
    return cfg.TIME_STEPS[-1]


def cumulative_days(n: int) -> float:
    return sum(step_length(k) for k in range(1, n + 1))


# ---------- batch CSV tables ----------
def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def read_table(path: str):
    """Returns (headers, {key: [float, ...]}). Empty if missing."""
    if not os.path.exists(path):
        return [], {}
    rows = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        for row in reader:
            if row:
                vals = []
                for v in row[1:]:
                    try:
                        vals.append(float(v))
                    except ValueError:
                        vals.append(0.0)
                rows[row[0]] = vals
    return headers, rows


def write_batch_column(path: str, key_header: str, batch_num: int, values: dict,
                       cumulative: bool = False) -> dict:
    """
    Writes/overwrites the column for batch_num (safe to re-run).
    cumulative=True adds the previous column's value (running totals).
    Returns {key: value written}.
    """
    headers, rows = read_table(path)
    if not headers:
        headers = [key_header]
    col = cfg.batch_header(batch_num)
    if col not in headers:
        headers.append(col)
    ci = headers.index(col) - 1
    ncols = len(headers) - 1

    written = {}
    for key in set(rows) | set(values):
        vals = list(rows.get(key, []))
        vals += [0.0] * (ncols - len(vals))
        new = values.get(key, 0.0)
        if cumulative and ci > 0:
            new += vals[ci - 1]
        vals[ci] = new
        rows[key] = vals
        written[key] = new

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for key in sorted(rows, key=natural_key):
            w.writerow([key] + [f"{v:.6f}" for v in rows[key][:ncols]])
    return written
