#!/bin/bash

# Submit this script with: sbatch resume_case.sh
#SBATCH --time=10:00:00             # walltime
#SBATCH --ntasks-per-node=56        # number of processor cores (i.e. tasks), set equal to "omp"
#SBATCH --nodes=1                   # number of nodes
#SBATCH --wckey art                 # Project Code
#SBATCH -J "test2_resume"           # job name
#SBATCH -e slurm_%x.err             # %j will be replaced by the SLURM_JOB_ID
#SBATCH -o slurm_%x.out             # %j will be replaced by the SLURM_JOB_ID
#SBATCH --mem=0                     # use all memory available on the node

# Resumes a workflow from an arbitrary completed batch.

# Define base directory to make pathing reliable
BASE_DIR="/projects/uwhtgr/HPBR/serpent/Isabella/New_Workflow_Testing"

# Load modules
module load python/3.10-miniforge-24.3.0
conda activate general
source /etc/profile.d/modules.sh 
module load use.exp_ctl serpent2
export TMPDIR=/tmp

# ========================================
# CYCLE RANGE CONFIGURATION
# ========================================
# START_CYCLE is the FIRST NEW cycle you want to create and run.
# It will read the state/bumat files from Batch$(START_CYCLE - 1).
# Example: If Batch9 is completed, set START_CYCLE=10 to copy Batch9 -> Batch10 and run.
START_CYCLE=10
END_CYCLE=18

# ========================================
# RESUME CYCLES LOOP
# ========================================
for ((cycle=START_CYCLE; cycle<=END_CYCLE; cycle++))
do
    prev_cycle=$((cycle - 1))

    echo "========================================"
    echo "Preparing cycle $cycle (from Batch$prev_cycle)"
    echo "========================================"

    # 1. Return to base directory
    cd "$BASE_DIR" || exit 1

    # 2. Safety Cleanup: Delete target directory if it exists from a previous partial run
    if [ -d "Batch$cycle" ]; then
        echo "Cleaning up existing Batch$cycle directory..."
        rm -rf "Batch$cycle"
    fi

    # 3. Copy previous batch directory to create the new batch directory
    echo "Copying Batch$prev_cycle to Batch$cycle..."
    cp -r "Batch$prev_cycle" "Batch$cycle"
    
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to copy directory Batch$prev_cycle."
        exit 1
    fi

    # 4. Enter the new batch directory
    cd "$BASE_DIR/Batch$cycle" || exit 1

    # 5. Run the material cycling script
    echo "Cycling fuel material..."
    python ../cycle_batch.py
    
    if [ $? -ne 0 ]; then
        echo "ERROR: cycle_batch.py failed on cycle $cycle."
        exit 1
    fi

    # 6. Run Serpent for the new cycle
    echo "Running Serpent for cycle $cycle..."
    mpirun -np 1 sss2 serpent.inp -omp 56

    if [ $? -ne 0 ]; then
        echo "ERROR: Serpent failed on cycle $cycle."
        exit 1
    fi

    echo "Serpent cycle $cycle completed successfully."

    # 7. Run the burnup tracking script
    echo "Calculating burnups for cycle $cycle..."
    python ../read_burnups.py "$cycle"

    if [ $? -ne 0 ]; then
        echo "ERROR: read_burnups.py failed on cycle $cycle."
        exit 1
    fi
    echo "Burnups for cycle $cycle tracked successfully."

done

echo "========================================"
echo "Cycles $START_CYCLE through $END_CYCLE completed successfully."
echo "========================================"