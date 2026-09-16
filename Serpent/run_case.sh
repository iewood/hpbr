#!/bin/bash

# previously ran on 32 nodes, 10 cores per node (bitterroot1)
# Submit this script with: sbatch run_case.sh
#SBATCH --time=08:00:00             # walltime
#SBATCH --ntasks-per-node=56        # number of processor cores (i.e. tasks), set equal to "omp"
#SBATCH --nodes=1                  # number of nodes
#SBATCH --wckey edu_res             # Project Code
#SBATCH -J "min_mflow_test"            # job name
#SBATCH -e slurm_%x.err             # %j will be replaced by the SLURM_JOB_ID
#SBATCH -o slurm_%x.out             # %j will be replaced by the SLURM_JOB_ID
#SBATCH --mem=0                     # use all memory available on the node

cd /projects/uwhtgr/HPBR/serpent/Isabella/basic_flow_model_CYCLE_TEST/
module load python/3.10-miniforge-24.3.0
conda activate general
source /etc/profile.d/modules.sh 
module load use.exp_ctl serpent2
export TMPDIR=/tmp

N_Cycles=9
burnup_steps=(1.0 2.0 3.0)

for ((cycle=0; cycle<=N_Cycles; cycle++))
do
    echo "========================================"
    echo "Starting cycle $cycle"
    echo "========================================"

    echo "Running Serpent..."
    mpirun -np 1 sss2 cycle${cycle}.inp -omp 56

    # Only reached after mpirun/Serpent has finished.
    if [ $? -ne 0 ]; then
        echo "ERROR: Serpent failed on cycle $cycle."
        exit 1
    fi

    echo "Serpent completed successfully."

    echo "Running Python update..."
    python cycle_pebbles.py "$cycle" "${burnup_steps[*]}" 

    if [ $? -ne 0 ]; then
        echo "ERROR: Python update failed on cycle $cycle."
        exit 1
    fi

    echo "Python update completed successfully."
    echo "Finished cycle $cycle"
    echo ""

    next_cycle=$((cycle + 1))

    mv cycle${cycle}.inp cycle${next_cycle}.inp
    mv ./inputs/distributions/pebble_geom${cycle}.inp ./inputs/distributions/pebble_geom${next_cycle}.inp # need to eventually do so files aren't overwritten
done

echo "All cycles completed."