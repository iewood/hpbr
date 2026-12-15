# censor_check.py
# Checks whether residence-time statistics are converged or still biased by the run
# ending (slow passes that started late have not finished yet).
# Reads the CSVs written by 1_process_kinematics.py; prints the report and saves it as
# censor_check.txt in the same folder.
#
# Usage:  python censor_check.py /path/to/post_process

import sys, os
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "."
ev = pd.read_csv(os.path.join(d, "pass_events.csv"))
pb = pd.read_csv(os.path.join(d, "pebble_summary.csv"))
fr = pd.read_csv(os.path.join(d, "exits_per_frame.csv"))
open_path = os.path.join(d, "open_passes.csv")
op = pd.read_csv(open_path) if os.path.exists(open_path) else None

lines = []
def out(s=""):
    print(s)
    lines.append(s)

first, last = fr.step.iloc[0], fr.step.iloc[-1]
spc = (last - first) / fr.cores_exited.iloc[-1]          # steps per core's worth of throughput
done = ev.dropna(subset=["residence_time"])
rt = done.residence_time
p99, p999 = np.percentile(rt, [99, 99.9])

out(f"Run: {last - first} steps = {fr.cores_exited.iloc[-1]:.2f} cores exited; 1 core-time = {spc:.0f} steps")
out(f"Completed passes: {len(rt)}")
out(f"  mean   {rt.mean():8.0f} steps ({rt.mean() / spc:.3f} core-times)")
out(f"  99th   {p99:8.0f} steps ({p99 / spc:.2f} core-times)")
out(f"  99.9th {p999:8.0f} steps ({p999 / spc:.2f} core-times)")
out(f"  max    {rt.max():8.0f} steps ({rt.max() / spc:.2f} core-times)   max/mean {rt.max() / rt.mean():.3f}")
window = last - done.entry_step.min()
out(f"Longest pass that could have been observed: {window:.0f} steps -> max uses {100 * rt.max() / window:.0f}% of it")

# Little's law: with a constant core inventory, the true mean residence time is about
# 1 core-time. A measured mean below that is mostly long passes cut off by the run ending.
out(f"\nExpected true mean (Little's law, constant inventory): ~{spc:.0f} steps (1 core-time)")
out(f"  measured mean is {100 * rt.mean() / spc:.1f}% of that")

# Unfinished passes = lower bounds on residence time
never = pb.started_in_core & pb.first_exit_step.isna()
out(f"\nOriginal-core pebbles never exited: {int(never.sum())}  (each resident > {last - first} steps)")

if op is not None:
    rec = op[op.entry_step.notna()]
    age = last - rec.entry_step
    out(f"Recycled passes still in progress at end: {len(rec)}  (exact entry steps from open_passes.csv)")
else:
    evs = ev.sort_values(["pebble_id", "exit_step"])
    gap = (evs.groupby("pebble_id").entry_step.shift(-1) - evs.exit_step).dropna()   # exit -> next entry
    g = gap.median() if len(gap) else 0
    last_exit = evs.groupby("pebble_id").exit_step.max()
    inprog = pb.loc[pb.in_core_at_end & (pb.n_exits > 0), "pebble_id"]
    age = last - (last_exit.loc[inprog] + g)
    out(f"Recycled passes still in progress at end: {len(age)}  (entry estimated, exit->re-entry gap ~{g:.0f} steps)")
out(f"  already older than the max completed pass:   {int((age > rt.max()).sum())}")
out(f"  already older than the 99.9th percentile:    {int((age > p999).sum())}")
out(f"  already older than the mean completed pass:  {int((age > rt.mean()).sum())}")

# Convergence: statistics of passes finished by each fraction of the run
out("\nUsing only passes finished by fraction of the run:")
out(f"  {'frac':>5} {'n':>8} {'mean':>8} {'99th':>8} {'99.9th':>8} {'max':>8} {'max/mean':>9} {'p99/mean':>9}")
for f in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    T = first + f * (last - first)
    r = rt[done.exit_step <= T]
    if len(r):
        q99, q999 = np.percentile(r, [99, 99.9])
        out(f"  {f:>5.0%} {len(r):8d} {r.mean():8.0f} {q99:8.0f} {q999:8.0f} {r.max():8.0f} "
            f"{r.max() / r.mean():9.3f} {q99 / r.mean():9.3f}")

txt = os.path.join(d, "censor_check.txt")
with open(txt, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"\nSaved: {txt}")