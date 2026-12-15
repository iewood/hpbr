"""
TEMPORARY: reanalyse a finished run with the corrected post-processing, no new Serpent runs.

Run from the run root (the folder containing Batch0/, Batch1/, ...):
    python rebuild_postprocessing.py                 # fix res files + rebuild every CSV
    python rebuild_postprocessing.py --peaking-only  # rebuild power_peaking.csv only
    python rebuild_postprocessing.py --skip-res      # don't touch the res files

Steps:
1. Res files: the old trim_batch.py never truncated serpent.inp_res.m, though it did delete the
   overshoot bumat/pow files. Each batch's cutoff is taken from its highest surviving pow file,
   and the res file is truncated to match. The original is kept once as serpent.inp_res.m.untrimmed.
   Running it again is safe.
2. CSVs: old ones are moved to csv_backup_<timestamp>/ and rebuilt batch by batch (GWd/MTU,
   fuelled-only peaking, per-zone max burnup, batch-to-batch discharge change).

The depletion itself does not need re-running: cycle_batch.py always read the last surviving
bumat, which the old trimmer did cut correctly.
"""
import argparse
import glob
import os
import shutil
import time

import config as cfg
import read_burnups
from pow_utils import list_pow_files
from trim_batch import truncate_res_file


def fix_res_file(batch_path: str) -> None:
    res = os.path.join(batch_path, cfg.RES_FILE)
    pow_files = list_pow_files(cfg.find_dist_dir(batch_path))
    if not os.path.exists(res) or not pow_files:
        print(f"  [WARNING] {batch_path}: missing res or pow files; res not fixed.")
        return
    cutoff = max(pow_files)
    original = res + ".untrimmed"
    if not os.path.exists(original):
        shutil.copy2(res, original)
    shutil.copy2(original, res)  # always truncate from the original
    truncate_res_file(res, cutoff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--peaking-only", action="store_true")
    ap.add_argument("--skip-res", action="store_true")
    ap.add_argument("--max-batch", type=int, default=None)
    args = ap.parse_args()

    batches = []
    for d in glob.glob(os.path.join(args.root, cfg.BATCH_DIR_PREFIX + "*")):
        m = cfg.BATCH_DIR_RE.search(d)
        if m and os.path.isdir(d):
            batches.append(int(m.group(1)))
    batches.sort()
    if args.max_batch is not None:
        batches = [b for b in batches if b <= args.max_batch]
    if not batches:
        raise SystemExit("No Batch directories found.")
    gaps = sorted(set(range(batches[0], batches[-1] + 1)) - set(batches))
    if gaps:
        print(f"[WARNING] Missing batches {gaps}; cumulative burnups will be wrong past them.")

    if not args.skip_res and not args.peaking_only:
        print("=== Fixing res files ===")
        for b in batches:
            fix_res_file(cfg.batch_dir(args.root, b))

    targets = [cfg.PEAKING_CSV] if args.peaking_only else cfg.ALL_CSVS
    backup = os.path.join(args.root, time.strftime("csv_backup_%Y%m%d_%H%M%S"))
    for name in targets:
        p = os.path.join(args.root, name)
        if os.path.exists(p):
            os.makedirs(backup, exist_ok=True)
            shutil.move(p, os.path.join(backup, name))
    if os.path.isdir(backup):
        print(f"Old CSVs moved to {backup}/")

    print("=== Rebuilding CSVs ===")
    for b in batches:
        read_burnups.run(b, cfg.batch_dir(args.root, b), args.root, peaking_only=args.peaking_only)
    print(f"Rebuilt {', '.join(targets)} for batches {batches[0]}-{batches[-1]}.")
    print("Now run plotting.py (set MIN_BATCH/MAX_BATCH in config.py).")


if __name__ == "__main__":
    main()
