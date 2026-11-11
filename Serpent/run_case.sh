#!/bin/bash

# previously ran on 32 nodes, 10 cores per node (bitterroot1)
# Submit this script with: sbatch run_case.sh
#SBATCH --time=16:00:00             # walltime
#SBATCH --ntasks-per-node=56        # number of processor cores (i.e. tasks), set equal to "omp"
#SBATCH --nodes=1                   # number of nodes
#SBATCH --wckey art                 # Project Code
#SBATCH -J "FullRun_260922"                  # job name
#SBATCH -e slurm_%x.err             # %j will be replaced by the SLURM_JOB_ID
#SBATCH -o slurm_%x.out             # %j will be replaced by the SLURM_JOB_ID
#SBATCH --mem=0                     # use all memory available on the node

# Runs a model from scratch, from batch0, with all fresh fuel

# Define base directory to make pathing reliable
BASE_DIR="/projects/uwhtgr/HPBR/serpent/Isabella/New_Workflow_Testing"


# Load modules
module load python/3.10-miniforge-24.3.0
conda activate general
source /etc/profile.d/modules.sh 
module load use.exp_ctl serpent2
export TMPDIR=/tmp

N_Cycles=18

CSV_FILES=(
    "$BASE_DIR/burnups_by_location.csv"
    "$BASE_DIR/discharge_burnups.csv"
    "$BASE_DIR/max_burnups.csv"
    "$BASE_DIR/mean_burnups.csv"
    "$BASE_DIR/power_peaking.csv"
)

echo "Clearing tracking CSV files before Batch 0..."
for file in "${CSV_FILES[@]}"; do
    if [ -f "$file" ]; then
        > "$file"      # Truncates file to 0 bytes (empties content while keeping the file)
        # rm -f "$file" # Use this line instead if you prefer to completely delete them
        echo "  -> Cleared: $file"
    fi
done

# ========================================
# CYCLE 0 (Initial Run)
# ========================================
echo "========================================"
echo "Starting cycle 0"
echo "========================================"

cd "$BASE_DIR/Batch0" || exit 1

echo "Running Serpent..."
mpirun -np 1 sss2 serpent.inp -omp 56

# Check if Cycle 0 Serpent failed
if [ $? -ne 0 ]; then
    echo "ERROR: Serpent failed on cycle 0."
    exit 1
fi
echo "Serpent cycle 0 completed successfully."

# Run the burnup tracking script for the initial cycle
echo "Calculating burnups for cycle 0..."
python ../read_burnups.py 0

if [ $? -ne 0 ]; then
    echo "ERROR: read_burnups.py failed on cycle 0."
    exit 1
fi
echo "Burnups for cycle 0 tracked successfully."

# ========================================
# CYCLES 1 to N
# ========================================
for ((cycle=1; cycle<=N_Cycles; cycle++))
do
    prev_cycle=$((cycle - 1))

    echo "========================================"
    echo "Preparing cycle $cycle"
    echo "========================================"

    # 1. Return to base directory to safely copy folders
    cd "$BASE_DIR" || exit 1

    # 2. Copy the previous batch to create the new batch
    echo "Copying Batch$prev_cycle to Batch$cycle..."
    cp -r "Batch$prev_cycle" "Batch$cycle"
    
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to copy directory Batch$prev_cycle."
        exit 1
    fi

    # 3. Enter the new batch directory
    cd "$BASE_DIR/Batch$cycle" || exit 1

    # 4. Run the material cycling script
    echo "Cycling fuel material..."
    python ../cycle_batch.py
    
    if [ $? -ne 0 ]; then
        echo "ERROR: cycle_batch.py failed on cycle $cycle."
        exit 1
    fi

    # 5. Run Serpent for the new cycle
    echo "Running Serpent for cycle $cycle..."
    mpirun -np 1 sss2 serpent.inp -omp 56

    if [ $? -ne 0 ]; then
        echo "ERROR: Serpent failed on cycle $cycle."
        exit 1
    fi

    echo "Serpent cycle $cycle completed successfully."

    # 6. Run the burnup tracking script
    echo "Calculating burnups for cycle $cycle..."
    python ../read_burnups.py "$cycle"

    if [ $? -ne 0 ]; then
        echo "ERROR: read_burnups.py failed on cycle $cycle."
        exit 1
    fi
    echo "Burnups for cycle $cycle tracked successfully."

done

echo "========================================"
echo "All $N_Cycles cycles completed successfully."
echo "========================================"