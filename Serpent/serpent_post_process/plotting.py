import os
import re
import glob
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION DASHBOARD
# ==========================================
PLOTS_TO_MAKE = {
    'col_keff': True,
}

FILE_PATTERN = "../res_files/cycle*.inp_res.m"

# Provide your burnup step intervals (in days) here. 
# For example, [1.0, 2.0, 3.0] creates a relative cycle of [0, 1, 3, 6] days.
USER_BURNUP_STEPS = [1.0, 2.0, 3.0] 

# ==========================================
# 2. DATA EXTRACTION
# ==========================================
def extract_all_values(filepath, variable_name):
    """
    Scans the file and extracts the first value from every line 
    where the specified variable name appears.
    """
    values = []
    pattern = re.compile(rf"{variable_name}\s*\(.*?=\s*\[\s*([+-]?\d+\.\d+[eE][+-]?\d+)")
    
    try:
        with open(filepath, 'r') as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    values.append(float(match.group(1)))
    except FileNotFoundError:
        print(f"Warning: Could not find {filepath}")
        
    return values

# ==========================================
# 3. MAIN EXECUTION & PLOTTING
# ==========================================
def main():
    files = glob.glob(FILE_PATTERN)
    try:
        files.sort(key=lambda x: int(re.search(r'cycle(\d+)', x).group(1)))
    except AttributeError:
        print("Error sorting files. Ensure they are named like 'cycle0.inp_res.m'.")
        return

    # Calculate relative days for a single cycle: e.g., [0.0, 1.0, 3.0, 6.0]
    cycle_relative_days = [0.0]
    for step in USER_BURNUP_STEPS:
        cycle_relative_days.append(cycle_relative_days[-1] + step)
    
    cycle_length = cycle_relative_days[-1]

    # Initialize master data storage
    all_burnup_days = []
    all_col_keff = []
    refueling_days = [] # Track this to draw nice vertical markers

    for file in files:
        cycle_match = re.search(r'cycle(\d+)', file)
        if cycle_match:
            cycle_num = int(cycle_match.group(1))
            
            # Calculate absolute days for this specific cycle
            x_vals = [day + (cycle_num * cycle_length) for day in cycle_relative_days]
            
            # Mark the start of a new cycle (greater than 0) for visual plotting
            if cycle_num > 0:
                refueling_days.append(x_vals[0])
            
            # Extract every instance of COL_KEFF in the file
            y_vals = extract_all_values(file, "COL_KEFF")
            
            # Ensure the output length matches our burnup steps
            if len(y_vals) == len(x_vals):
                all_burnup_days.extend(x_vals)
                all_col_keff.extend(y_vals)
            elif y_vals:
                print(f"Warning: {file} has {len(y_vals)} values for COL_KEFF, expected {len(x_vals)}.")

    # Plot: COL_KEFF vs. Burnup (Days)
    if PLOTS_TO_MAKE.get('col_keff') and all_burnup_days:
        plt.figure(figsize=(10, 6))
        
        # The main sawtooth plot
        plt.plot(all_burnup_days, all_col_keff, marker='o', linestyle='-', color='blue')
        
        # Add visual markers for refueling days
        for r_day in refueling_days:
            plt.axvline(x=r_day, color='gray', linestyle=':', alpha=0.6)
            
        plt.title('COL_KEFF vs. Cumulative Burnup', fontsize=14)
        plt.xlabel('Days', fontsize=12)
        plt.ylabel('K-eff', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.4)
        
        output_filename = 'plot_col_keff.png'
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"Saved {output_filename}")
        plt.close()

if __name__ == "__main__":
    main()