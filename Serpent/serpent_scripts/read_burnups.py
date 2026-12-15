"""
Per-batch post-processing. Run inside a Batch directory after trim_batch.py:
    python ../read_burnups.py <batch_num>
Writes to CSVs in the run root (parent directory). Re-running a batch is safe.
"""
import csv
import os
import re
import sys
from collections import defaultdict

import numpy as np

import config as cfg
from pow_utils import (cumulative_days, fuel_mask, list_pow_files, read_pow_file,
                       read_table, step_length, write_batch_column)

PEAKING_HEADERS = ["Day", "Batch", "Step", "Power_Peaking", "Max_Power_W", "Mean_Fuel_Power_W",
                   "Universe", "X", "Y", "Z"]


def update_power_peaking(dist_dir: str, batch_num: int, csv_path: str) -> None:
    """Peaking = max pebble power / mean power over FUELLED pebbles only (power > 0)."""
    pow_files = list_pow_files(dist_dir)
    if not pow_files:
        print(f"Warning: no power files in '{dist_dir}' for peaking.")
        return

    kept, batch_start_day = [], 0.0
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for r in reader:
                try:
                    if int(r[1]) < batch_num:
                        kept.append(r)
                        batch_start_day = max(batch_start_day, float(r[0]))
                except (ValueError, IndexError):
                    continue

    print(f"\nPower peaking for Batch {batch_num} (fuelled pebbles only)...")
    new_rows = []
    for n, path in pow_files.items():
        xyz, uni, pw = read_pow_file(path)
        mask = fuel_mask(uni, pw)
        if not mask.any():
            print(f"  [WARNING] pow{n}: no fuelled pebbles found.")
            continue
        fuel_idx = np.flatnonzero(mask)
        i = fuel_idx[np.argmax(pw[fuel_idx])]
        mean_p = pw[fuel_idx].mean()
        peaking = pw[i] / mean_p
        day = batch_start_day + cumulative_days(n)
        x, y, z = xyz[i]
        new_rows.append([f"{day:.2f}", str(batch_num), f"pow{n}", f"{peaking:.5f}", f"{pw[i]:.2f}",
                         f"{mean_p:.2f}", uni[i], f"{x:.3f}", f"{y:.3f}", f"{z:.3f}"])
        print(f"  -> pow{n} | Day {day:7.1f} | Peaking {peaking:.4f} | Max {pw[i]:8.2f} W "
              f"({uni[i]}) at ({x:8.2f}, {y:8.2f}, {z:8.2f})")

    rows = kept + new_rows
    rows.sort(key=lambda r: (float(r[0]), int(r[1]), int(r[2].replace("pow", ""))))
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PEAKING_HEADERS)
        w.writerows(rows)


def batch_incremental_burnups(dist_dir: str, max_step: int | None = None, quiet: bool = False):
    """
    Burnup gained this batch by each fuelled universe (zone-location), GWd/MTU:
      mean: zone-average pebble power each step
      max:  the zone's highest pebble power each step (summed over steps)
    max_step limits the sum to steps 1..max_step.
    """
    pow_files = {n: p for n, p in list_pow_files(dist_dir).items()
                 if n > 0 and (max_step is None or n <= max_step)}
    if not pow_files:
        raise FileNotFoundError(f"No depleted power files (pow1+) in '{dist_dir}'.")
    if not quiet:
        print(f"Burnup steps: {list(pow_files)} in {dist_dir}")

    inc_mean, inc_max = defaultdict(float), defaultdict(float)
    for n, path in pow_files.items():
        _, uni, pw = read_pow_file(path)
        dt = step_length(n)
        if n - 1 >= len(cfg.TIME_STEPS):
            print(f"  [WARNING] pow{n} is beyond TIME_STEPS; using {dt} d.")
        by_uni = defaultdict(list)
        for u, p in zip(uni, pw):
            if cfg.FUEL_UNIVERSE_RE.match(u):
                by_uni[u].append(p)
        for u, ps in by_uni.items():
            inc_mean[u] += cfg.burnup_gwd_per_mtu(sum(ps) / len(ps), dt)
            inc_max[u] += cfg.burnup_gwd_per_mtu(max(ps), dt)
    return inc_mean, inc_max


def discharge_values(locs: dict) -> dict:
    """{zone: value at Loc_<zone>1}."""
    out = {}
    for loc, bu in locs.items():
        zone = loc[4:].rstrip("0123456789")
        if loc[4 + len(zone):] == "1":
            out[zone] = bu
    return out


def location_burnups(totals: dict, batch_num: int) -> dict:
    out = {}
    for u, bu in totals.items():
        m = cfg.FUEL_UNIVERSE_RE.match(u)
        if m:
            s = int(m.group(2)) - batch_num
            if s >= 1:
                out[f"Loc_{m.group(1)}{s}"] = bu
    return out


def discharge_pebble_counts(dist_dir: str, batch_num: int) -> dict:
    """{zone: number of pebbles at Loc 1} (the pebbles discharged at the end of this batch)."""
    pow_files = list_pow_files(dist_dir)
    _, uni, _ = read_pow_file(next(iter(pow_files.values())))
    counts = defaultdict(int)
    for u in uni:
        m = cfg.FUEL_UNIVERSE_RE.match(u)
        if m and int(m.group(2)) - batch_num == 1:
            counts[m.group(1)] += 1
    return dict(counts)


def location_burnups_at_step(root: str, batch_num: int, step: int):
    """
    {Loc_Xs: zone-average cumulative burnup at the end of `step` in batch `batch_num`},
    or None if that batch didn't keep `step` (trimmed earlier) or its files are missing.
    = total before the batch (mean_burnups.csv, column batch_num-1) + steps 1..step of this batch.
    """
    if batch_num < 0:
        return None
    dist = cfg.find_dist_dir(cfg.batch_dir(root, batch_num))
    pow_files = list_pow_files(dist)
    if step not in pow_files:
        return None
    inc, _ = batch_incremental_burnups(dist, max_step=step, quiet=True)
    headers, table = read_table(os.path.join(root, cfg.MEAN_CSV))
    h = cfg.batch_header(batch_num - 1)
    ci = headers.index(h) - 1 if h in headers else None
    totals = {u: (table[u][ci] if ci is not None and u in table else 0.0) + bu for u, bu in inc.items()}
    return location_burnups(totals, batch_num)


def update_burnup_change(root: str, batch_num: int, discharge: dict, counts: dict) -> None:
    """
    Batch-to-batch convergence measures (zone-average burnups, GWd/MTU), one row per batch:
      Core_Avg_BU / Core_Delta: pebble-weighted core-average discharge burnup,
          sum(n_z * BU_z) / sum(n_z) with n_z the pebbles discharged from zone z, and its change.
      Max_Discharge_Delta / Zone: largest change in a zone's discharge burnup.
      Max_Loc_Delta / Loc: largest change over ALL zone-locations, comparing burnup at the end
          of depletion step COMPARE_STEP in batch N with the same step in batch N-1.
    """
    path = os.path.join(root, cfg.DELTA_CSV)
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("Batch", "").isdigit():
                    rows[int(r["Batch"])] = r
    rows.pop(batch_num, None)

    zones = [z for z in discharge if counts.get(z, 0) > 0]
    missing = sorted(set(discharge) - set(zones))
    if missing:
        print(f"  [WARNING] no Loc 1 pebbles counted for zone(s) {missing}; left out of the core average.")
    n_tot = sum(counts[z] for z in zones)
    core = sum(counts[z] * discharge[z] for z in zones) / n_tot if n_tot else float("nan")

    row = {"Batch": str(batch_num), "Core_Avg_BU": f"{core:.6f}", "Discharged_Pebbles": str(n_tot),
           "Compare_Step": str(cfg.COMPARE_STEP)}
    msg = [f"core-avg discharge BU {core:.4f} {cfg.BURNUP_UNIT}"]

    prev = rows.get(batch_num - 1)
    if prev and prev.get("Core_Avg_BU"):
        row["Core_Delta"] = f"{core - float(prev['Core_Avg_BU']):.6f}"
        msg.append(f"core change {float(row['Core_Delta']):+.4f}")

    # Largest change in zone discharge burnup
    headers, table = read_table(os.path.join(root, cfg.DISCHARGE_CSV))
    hp, hc = cfg.batch_header(batch_num - 1), cfg.batch_header(batch_num)
    if hp in headers and hc in headers:
        ip, ic = headers.index(hp) - 1, headers.index(hc) - 1
        deltas = {z: vals[ic] - vals[ip] for z, vals in table.items()}
        z = max(deltas, key=lambda k: abs(deltas[k]))
        row["Max_Discharge_Delta"], row["Max_Discharge_Zone"] = f"{deltas[z]:.6f}", z
        msg.append(f"largest discharge-zone change {deltas[z]:+.4f} ({z})")

    # Largest change over all zone-locations at the same depletion step
    if batch_num > 0:
        cur = location_burnups_at_step(root, batch_num, cfg.COMPARE_STEP)
        old = location_burnups_at_step(root, batch_num - 1, cfg.COMPARE_STEP)
        if cur is None or old is None:
            print(f"  [WARNING] step {cfg.COMPARE_STEP} not kept in batch {batch_num if cur is None else batch_num - 1}"
                  f" (trimmed earlier or files missing); location change skipped.")
        else:
            deltas = {loc: cur[loc] - old[loc] for loc in cur.keys() & old.keys()}
            loc = max(deltas, key=lambda k: abs(deltas[k]))
            row["Max_Loc_Delta"], row["Max_Loc"] = f"{deltas[loc]:.6f}", loc
            msg.append(f"largest location change at step {cfg.COMPARE_STEP} {deltas[loc]:+.4f} ({loc})")

    print("  -> " + " | ".join(msg))
    rows[batch_num] = row

    fields = ["Batch", "Core_Avg_BU", "Core_Delta", "Max_Discharge_Delta", "Max_Discharge_Zone",
              "Max_Loc_Delta", "Max_Loc", "Compare_Step", "Discharged_Pebbles"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for b in sorted(rows):
            w.writerow(rows[b])


KEFF_HEADERS = ["Batch", "BOC_Day", "EOC_Day", "Steps_Kept", "BOC_keff", "BOC_err", "EOC_keff", "EOC_err"]


def read_res_keff(res_path: str):
    """[(keff, rel_err), ...] for every COL_KEFF entry left in the (trimmed) res file."""
    out = []
    with open(res_path) as f:
        for line in f:
            if line.strip().startswith("COL_KEFF"):
                m = re.search(r"=\s*\[\s*([0-9.Ee+-]+)\s+([0-9.Ee+-]+)", line)
                if m:
                    out.append((float(m.group(1)), float(m.group(2))))
    return out


def update_keff_summary(batch_path: str, root: str, batch_num: int) -> None:
    """Records BOC (step 0) and EOC (last kept step) k_eff for this batch."""
    res = os.path.join(batch_path, cfg.RES_FILE)
    if not os.path.exists(res):
        print(f"  [WARNING] {res} not found; k_eff summary skipped.")
        return
    keffs = read_res_keff(res)
    if not keffs:
        print(f"  [WARNING] no COL_KEFF in {res}; k_eff summary skipped.")
        return

    path = os.path.join(root, cfg.KEFF_CSV)
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for r in reader:
                if r and r[0].isdigit():
                    rows[int(r[0])] = r
    rows.pop(batch_num, None)

    prev = [b for b in rows if b < batch_num]
    boc_day = float(rows[max(prev)][2]) if prev else 0.0
    steps = len(keffs) - 1
    eoc_day = boc_day + cumulative_days(steps)
    (k0, e0), (k1, e1) = keffs[0], keffs[-1]
    rows[batch_num] = [str(batch_num), f"{boc_day:.2f}", f"{eoc_day:.2f}", str(steps),
                       f"{k0:.5f}", f"{e0:.5f}", f"{k1:.5f}", f"{e1:.5f}"]
    print(f"  -> k_eff: BOC {k0:.5f} (day {boc_day:.1f}) | EOC {k1:.5f} (day {eoc_day:.1f}, step {steps})")

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(KEFF_HEADERS)
        for b in sorted(rows):
            w.writerow(rows[b])


def run(batch_num: int, batch_path: str = ".", root: str = "..", peaking_only: bool = False) -> None:
    dist_dir = cfg.find_dist_dir(batch_path)
    out = lambda name: os.path.join(root, name)

    print(f"\nTracking Batch {batch_num} ({batch_path})...")
    update_power_peaking(dist_dir, batch_num, out(cfg.PEAKING_CSV))
    if peaking_only:
        return

    inc_mean, inc_max = batch_incremental_burnups(dist_dir)
    totals_mean = write_batch_column(out(cfg.MEAN_CSV), "Identifier", batch_num, inc_mean, cumulative=True)
    totals_max = write_batch_column(out(cfg.MAX_CSV), "Identifier", batch_num, inc_max, cumulative=True)

    locs_mean = location_burnups(totals_mean, batch_num)
    write_batch_column(out(cfg.LOCATION_CSV), "Location", batch_num, locs_mean)
    discharge = discharge_values(locs_mean)
    write_batch_column(out(cfg.DISCHARGE_CSV), "Zone", batch_num, discharge)
    write_batch_column(out(cfg.MAX_DISCHARGE_CSV), "Zone", batch_num,
                       discharge_values(location_burnups(totals_max, batch_num)))
    update_burnup_change(root, batch_num, discharge, discharge_pebble_counts(dist_dir, batch_num))
    update_keff_summary(batch_path, root, batch_num)
    print("\nAll tracking CSVs updated.\n")


if __name__ == "__main__":
    try:
        b = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    except ValueError:
        sys.exit("Error: batch number must be an integer.")
    run(b)