"""Trims a finished batch to its last critical depletion step. Run inside the Batch directory."""
import glob
import os
import re
import sys

import config as cfg
from pow_utils import list_pow_files


def get_cutoff_step(res_filepath: str) -> int:
    if not os.path.exists(res_filepath):
        sys.exit(f"ERROR: result file '{res_filepath}' not found.")

    keffs = []
    with open(res_filepath) as f:
        for line in f:
            if line.strip().startswith("COL_KEFF"):
                m = re.search(r"=\s*\[\s*([0-9.Ee+\-]+)", line)
                if m:
                    keffs.append(float(m.group(1)))
    if not keffs:
        sys.exit("ERROR: could not parse any COL_KEFF data.")

    valid = [i for i, k in enumerate(keffs) if k >= cfg.TARGET_KEFF]
    if not valid:
        print(f"  [WARNING] k_eff < {cfg.TARGET_KEFF} already at step 0 (k = {keffs[0]:.5f}). "
              f"Keeping step 0 only: the next batch gets NO depletion from this one.")
        return 0
    cutoff = max(valid)
    if cutoff == len(keffs) - 1:
        print(f"  [WARNING] k_eff never dropped below {cfg.TARGET_KEFF} (last k = {keffs[-1]:.5f}); "
              f"keeping all {len(keffs)} steps. Consider more/longer depletion steps.")
    else:
        print(f"Evaluation complete: k_eff drops below {cfg.TARGET_KEFF} after step {cutoff}.")
    return cutoff


def truncate_res_file(res_filepath: str, cutoff_step: int) -> None:
    """
    Removes the overshoot steps. Serpent writes one block per depletion step, each
    starting with '% Increase counter:' (the idx line inside is always 'idx = 1;' or
    'idx = idx + 1;', so it can't be used to number the blocks). Keeps blocks 0..cutoff.
    """
    tmp = res_filepath + ".tmp"
    block = -1
    with open(res_filepath) as fin, open(tmp, "w") as fout:
        for line in fin:
            if line.strip().startswith("% Increase counter"):
                block += 1
            if block > cutoff_step:
                continue
            fout.write(line)
    os.replace(tmp, res_filepath)
    print(f"  -> Truncated {res_filepath} to steps 0-{cutoff_step} ({block + 1} blocks in original).")


def purge_overshoot_files(cutoff_step: int) -> None:
    removed = set()
    for f in os.listdir("."):
        m = cfg.BUMAT_RE.search(f)
        if m and int(m.group(1)) > cutoff_step:
            os.remove(f)
            removed.add(int(m.group(1)))
    for n, f in list_pow_files(cfg.find_dist_dir(".")).items():
        if n > cutoff_step:
            os.remove(f)
            removed.add(n)
    if removed:
        print(f"  -> Purged {len(removed)} overshoot step(s): {', '.join(map(str, sorted(removed)))}.")
    else:
        print("  -> No overshoot steps to remove.")


if __name__ == "__main__":
    print("\n--- Starting Dynamic Batch Trimmer ---")
    cutoff = get_cutoff_step(cfg.RES_FILE)
    truncate_res_file(cfg.RES_FILE, cutoff)
    purge_overshoot_files(cutoff)
    print("--- Batch Trimming Finished ---\n")
