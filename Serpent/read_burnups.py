import os
import glob
import re
import csv
import sys
from collections import defaultdict

# ==========================================
# CONFIGURATION VARIABLES
# ==========================================
TIME_STEPS = [0.5, 0.5, 2.0, 2.0, 5.0, 5.0, 10.0]         
INITIAL_U_MASS_GRAMS = 7.363    
# ==========================================

def read_pebble_powers(filepath):
    pebble_powers = defaultdict(list)
    with open(filepath, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) >= 6:
                pebble_universe = parts[4]
                try:
                    power_w = float(parts[5])
                    pebble_powers[pebble_universe].append(power_w)
                except ValueError:
                    continue
    return pebble_powers

def calculate_batch_incremental_burnups(dist_dir, time_steps, mass_g):
    batch_inc_mean = defaultdict(float)
    batch_inc_max = defaultdict(float)
    mass_mtu = mass_g / 1.0e6
    
    # Dynamically find all available power files
    search_pattern = os.path.join(dist_dir, 'pebble_geom.inp_pow*.m')
    files = glob.glob(search_pattern)
    
    if not files:
        raise FileNotFoundError(f"CRITICAL ERROR: No power files found matching '{search_pattern}'. Check your directory path.")
        
    # Extract the step number (N) and sort files chronologically
    pattern = re.compile(r'pebble_geom\.inp_pow(\d+)\.m')
    file_map = {}
    for f in files:
        match = pattern.search(os.path.basename(f))
        if match:
            file_map[int(match.group(1))] = f
            
    sorted_ns = sorted(file_map.keys())
    print(f"Found {len(sorted_ns)} power files: {sorted_ns} in {dist_dir}")
    
    total_pebbles_loaded = 0

    for idx, n in enumerate(sorted_ns):
        # Match the file with the corresponding time step (fallback to last delta_t if files exceed time_steps)
        delta_t = time_steps[idx] if idx < len(time_steps) else time_steps[-1]
        filepath = file_map[n]
        
        pebble_powers = read_pebble_powers(filepath)
        pebble_count = sum(len(v) for v in pebble_powers.values())
        total_pebbles_loaded += pebble_count
        print(f"  -> Parsed {pebble_count} pebbles from {os.path.basename(filepath)} (using delta_t = {delta_t} days)")
        
        for universe, powers in pebble_powers.items():
            if not powers:
                continue
            mean_power_mw = (sum(powers) / len(powers)) / 1.0e6
            max_power_mw = max(powers) / 1.0e6
            
            batch_inc_mean[universe] += (mean_power_mw * delta_t) / mass_mtu
            batch_inc_max[universe] += (max_power_mw * delta_t) / mass_mtu
            
    if total_pebbles_loaded == 0:
        raise ValueError("Files were found, but 0 pebble powers were successfully parsed from them.")
            
    return batch_inc_mean, batch_inc_max

def parse_float(val):
    try:
        return float(val)
    except ValueError:
        return 0.0

def read_previous_burnups(csv_filepath):
    history = {}
    headers = []
    if not os.path.exists(csv_filepath):
        return ['Identifier'], history
        
    with open(csv_filepath, 'r', newline='') as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            return ['Identifier'], history
            
        for row in reader:
            if row and len(row) > 1:
                history[row[0]] = [parse_float(val) for val in row[1:]]
    return headers, history

def update_and_save_burnups(batch_inc_burnups, batch_num, csv_filepath):
    headers, history = read_previous_burnups(csv_filepath)
    target_header = f'Batch_{batch_num}_(MWd/MTU)'
    
    if target_header in headers:
        col_idx = headers.index(target_header) - 1
    else:
        headers.append(target_header)
        col_idx = len(headers) - 2

    updated_rows = []
    current_totals = {}
    all_universes = set(history.keys()).union(set(batch_inc_burnups.keys()))
    
    for universe in all_universes:
        inc_bu = batch_inc_burnups.get(universe, 0.0)
        past_records = history.get(universe, [])
        
        row_values = list(past_records)
        while len(row_values) < col_idx:
            row_values.append(0.0)
            
        prev_total = row_values[col_idx - 1] if col_idx > 0 and col_idx - 1 < len(row_values) else 0.0
        new_total = prev_total + inc_bu
        
        if col_idx < len(row_values):
            row_values[col_idx] = new_total
        else:
            row_values.append(new_total)
            
        updated_rows.append([universe] + row_values)
        current_totals[universe] = new_total
        
    updated_rows.sort(key=lambda x: x[0])
    with open(csv_filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(updated_rows)
        
    return current_totals

def update_location_burnups(current_totals, batch_num, csv_filepath):
    pattern = re.compile(r'^pebble([A-Za-z]+)(\d+)$') 
    location_burnups = {}
    
    for universe, total_bu in current_totals.items():
        match = pattern.match(universe)
        if match:
            letter = match.group(1)
            m = int(match.group(2))
            
            s = m - batch_num
            if s >= 1:
                loc_id = f"Loc_{letter}{s}"
                location_burnups[loc_id] = total_bu

    headers, history = read_previous_burnups(csv_filepath)
    if headers == ['Identifier']:
        headers = ['Location']
        
    target_header = f'Batch_{batch_num}_(MWd/MTU)'
    if target_header in headers:
        col_idx = headers.index(target_header) - 1
    else:
        headers.append(target_header)
        col_idx = len(headers) - 2

    updated_rows = []
    all_locations = set(history.keys()).union(set(location_burnups.keys()))
    
    for loc_id in all_locations:
        current_bu = location_burnups.get(loc_id, 0.0)
        past_records = history.get(loc_id, [])
        
        row_values = list(past_records)
        while len(row_values) < col_idx:
            row_values.append(0.0)
            
        if col_idx < len(row_values):
            row_values[col_idx] = current_bu
        else:
            row_values.append(current_bu)
            
        updated_rows.append([loc_id] + row_values)
        
    def sort_key(row):
        match = re.match(r'Loc_([A-Za-z]+)(\d+)$', row[0])
        if match:
            return (match.group(1), int(match.group(2)))
        return (row[0], 0)

    updated_rows.sort(key=sort_key)
    with open(csv_filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(updated_rows)
        
    return location_burnups

def update_discharge_burnups(location_burnups, batch_num, discharge_csv_filepath):
    discharge_values = {}
    for loc_id, bu in location_burnups.items():
        match = re.match(r'^Loc_([A-Za-z]+)1$', loc_id)
        if match:
            letter = match.group(1)
            discharge_values[letter] = bu

    headers, history = read_previous_burnups(discharge_csv_filepath)
    if headers == ['Identifier']:
        headers = ['Zone']
        
    target_header = f'Batch_{batch_num}_(MWd/MTU)'
    if target_header in headers:
        col_idx = headers.index(target_header) - 1
    else:
        headers.append(target_header)
        col_idx = len(headers) - 2

    updated_rows = []
    all_zones = set(history.keys()).union(set(discharge_values.keys()))
    
    for zone in all_zones:
        bu = discharge_values.get(zone, 0.0)
        past_records = history.get(zone, [])
        
        row_values = list(past_records)
        while len(row_values) < col_idx:
            row_values.append(0.0)
            
        if col_idx < len(row_values):
            row_values[col_idx] = bu
        else:
            row_values.append(bu)
            
        updated_rows.append([zone] + row_values)
        
    updated_rows.sort(key=lambda x: x[0])
    with open(discharge_csv_filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(updated_rows)

if __name__ == "__main__":
    batch_num = 0
    if len(sys.argv) > 1:
        try:
            batch_num = int(sys.argv[1])
        except ValueError:
            print("Error: Batch number must be an integer.")
            sys.exit(1)
            
    # Dynamic path resolution to handle your exact file structure
    if os.path.exists('inputs/distributions'):
        dist_dir = 'inputs/distributions'
    elif os.path.exists('distributions'):
        dist_dir = 'distributions'
    else:
        # Fallback for the error message if neither exists
        dist_dir = 'inputs/distributions'
    
    mean_csv = '../mean_burnups.csv'
    max_csv = '../max_burnups.csv'
    location_csv = '../burnups_by_location.csv'
    discharge_csv = '../discharge_burnups.csv'
    
    print(f"\nTracking burnups for Batch {batch_num}...")
    
    batch_inc_mean, batch_inc_max = calculate_batch_incremental_burnups(
        dist_dir, TIME_STEPS, INITIAL_U_MASS_GRAMS
    )
    
    current_totals_mean = update_and_save_burnups(batch_inc_mean, batch_num, mean_csv)
    update_and_save_burnups(batch_inc_max, batch_num, max_csv)
    
    location_burnups = update_location_burnups(current_totals_mean, batch_num, location_csv)
    update_discharge_burnups(location_burnups, batch_num, discharge_csv)

    print("Burnup data successfully updated across all tracking CSVs.\n")