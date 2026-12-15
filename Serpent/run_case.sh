#!/bin/bash

# Submit this script with: sbatch run_case.sh
#SBATCH --time=16:00:00             # walltime
#SBATCH --nodes=3                   # number of nodes
#SBATCH --ntasks-per-node=1         # 1 MPI task per node (for Serpent hybrid parallelism)
#SBATCH --cpus-per-task=56          # 56 OpenMP threads per MPI task
#SBATCH --wckey art                 # Project Code
#SBATCH -J "Run_0_12"               # job name
#SBATCH -e slurm_%x.err
#SBATCH -o slurm_%x.out
#SBATCH --mem=0                     # use all memory available on the node

# Runs a model from scratch, from Batch0, with all fresh fuel.
# BASE_DIR must contain Batch0/ (fresh inputs) and the Python scripts:
#   config.py pow_utils.py trim_batch.py cycle_batch.py read_burnups.py plotting.py

BASE_DIR="/projects/uwhtgr/HPBR/serpent/Isabella/reflect140_2"

# Load modules
module load python/3.10-miniforge-24.3.0
conda activate general
source /etc/profile.d/modules.sh
module load use.exp_ctl serpent2
export TMPDIR=/tmp

N_Cycles=12

# Serpent outputs and leftovers to remove before a batch runs
clean_outputs() {
    rm -f serpent.inp.bumat* serpent.inp_res.m serpent.inp_res.m.untrimmed serpent.inp_res.m.tmp \
          serpent.inp_vol.m serpent.inp_his* serpent.inp_dep.m
    rm -f inputs/distributions/*pow*.m distributions/*pow*.m 2>/dev/null
}

# Runs Serpent, trim and burnup tracking in the current Batch directory
run_batch() {
    local cycle=$1

    echo "Running Serpent for cycle $cycle on 3 nodes..."
    mpirun -np 3 sss2 serpent.inp -omp 56 || { echo "ERROR: Serpent failed on cycle $cycle."; exit 1; }
    echo "Serpent cycle $cycle completed successfully."

    echo "Evaluating k_eff and trimming overshoot steps..."
    python ../trim_batch.py || { echo "ERROR: trim_batch.py failed on cycle $cycle."; exit 1; }

    echo "Calculating burnups for cycle $cycle..."
    python ../read_burnups.py "$cycle" || { echo "ERROR: read_burnups.py failed on cycle $cycle."; exit 1; }
    echo "Burnups for cycle $cycle tracked successfully."
}

# ========================================
# Clear tracking CSVs (list comes from config.py, so it never goes stale)
# ========================================
cd "$BASE_DIR" || exit 1
echo "Removing tracking CSV files before Batch 0..."
python -c "import config, os; [os.remove(f) or print('  -> Removed', f) for f in config.ALL_CSVS if os.path.exists(f)]" \
    || { echo "ERROR: could not clear CSVs."; exit 1; }

# ========================================
# CYCLE 0 (Initial Run)
# ========================================
echo "========================================"
echo "Starting cycle 0"
echo "========================================"
cd "$BASE_DIR/Batch0" || exit 1
clean_outputs
run_batch 0

# ========================================
# CYCLES 1 to N
# ========================================
for ((cycle=1; cycle<=N_Cycles; cycle++)); do
    prev_cycle=$((cycle - 1))
    echo "========================================"
    echo "Preparing cycle $cycle"
    echo "========================================"

    cd "$BASE_DIR" || exit 1
    if [ -d "Batch$cycle" ]; then
        echo "Cleaning up existing Batch$cycle directory..."
        rm -rf "Batch$cycle"
    fi

    echo "Copying Batch$prev_cycle to Batch$cycle..."
    cp -r "Batch$prev_cycle" "Batch$cycle" || { echo "ERROR: failed to copy Batch$prev_cycle."; exit 1; }
    cd "$BASE_DIR/Batch$cycle" || exit 1

    # Needs the previous batch's last kept bumat, so it runs BEFORE clean_outputs
    echo "Cycling fuel material..."
    python ../cycle_batch.py || { echo "ERROR: cycle_batch.py failed on cycle $cycle."; exit 1; }

    echo "Cleaning up output files copied from the previous batch..."
    clean_outputs
    run_batch "$cycle"
done

# ========================================
# Plots
# ========================================
cd "$BASE_DIR" || exit 1
echo "Making plots..."
python plotting.py || echo "WARNING: plotting.py failed (check MIN_BATCH/MAX_BATCH in config.py)."

echo "========================================"
echo "All $N_Cycles cycles completed successfully."
echo "========================================"
