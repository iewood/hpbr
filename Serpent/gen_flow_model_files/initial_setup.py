# Reads in an already generated pebble_geom.inp
# Updates the following files in the new output directory: 
    # Serpent.inp: updates graphite volume and reflector dimensions
    # Duplicates triso distribution for each zone, requires original
    # particle_universes.inp: expects coolant and pebble bed to be already defined. Adds matrix cells and triso pbeds
# Generates the following files from scratch in the new output directory: 
    # fuel_materials.inp
    # triso_particles.inp
    # pebble_particles.inp
    
import pandas as pd
import math
import re # for updating the files
import os
import shutil # for copying files without overwriting
from collections import defaultdict
import json

# --- Output Configuration ---
MODEL_PREFIX = "SerpentModel"

# Pebble geometry input data info
GRAPH_PEB = "graph_peb"
PEBGEO_FILEPATH = "inputs/distributions/pebble_geom.inp"
COLUMN_NAMES = ["x", "y", "z", "zone"]
COLUMN_INDICES = [0, 1, 2, 4]

# Reflector/Core dimensions (cm)
CORE_R = 75 # cm
CORE_H = 400 # cm
REFL_TH = 70 # cm

# Pebble dimensions 
PEBBLE_RADIUS = 3.0 # cm
FUELED_INNER_RADIUS = 2.5 # cm
NUM_KERNELS = 19000
KERNEL_RADIUS = 0.02125  # cm
BUFFER_OUTER_RADIUS = 0.04250 # cm

# --- Isotope Constants ---
ENRICHMENT = 0.12
TOTAL_U_ATOM_DENSITY = 0.02445
U234_ATOM_DENSITY = 0.000007
U236_ATOM_DENSITY = 0.000003

# --- Source File Paths ---
INPUT_DIR = "./inputs/"
DIST_DIR = os.path.join(INPUT_DIR, "distributions")
TEMPLATE_TRISO_PATH = os.path.join(DIST_DIR, "triso.inp")
PARTICLE_UNIV_PATH = os.path.join(INPUT_DIR, "particle_universes.inp")
SOURCE_SERPENT_INP = "serpent.inp"

# --- Material Rendering Colors ---
UO2_RGB = "128 0 0"  # Dark red
MATRIX_COLORS = [
    "14 220 0",    # lime green
    "102 0 146",   # dark purple
    "0 0 230",   # blue
    "255 186 242",   # light pink
    "48 213 200", #turquoise
    "220 0 0",    # red
    "23 110 15", # dark green
    "222 189 143", # tan
    "40 192 255", # light blue
    "209 216 34", # yellow
    "160 0 220", # purple
    "255 120 0", # orange
]

#function to load data from PEBGEO_FILEPATH
def load_pebble_data(filepath: str) -> pd.DataFrame:
    """Reads a .inp pebble bed distribution file into a Pandas DataFrame."""
    df = pd.read_csv(
        filepath,
        sep=r"\s+",  # matches 1 or more spaces/tabs (regex seperator)
        header=None,  # no header row
        usecols=COLUMN_INDICES, # ignore radii column since they're the same
        names=COLUMN_NAMES,  # sssign column names
        engine="python",  # Regex separator requires the python engine
    )

    return df

def calculate_graphite_volume(num_graphite: int, num_fueled: int) -> float:
    """Calculates the total volume of all graphite in the core in cm^3. This includes graphite pebbles, refelector, and the non-fueled shell of fueled pebbles"""
    
    # 1. Reflector Volume
    vol_outer_cylinder = math.pi * (CORE_R + REFL_TH)**2 * (CORE_H + 2 * REFL_TH)
    vol_inner_cylinder = math.pi * (CORE_R**2) * CORE_H
    vol_reflector = vol_outer_cylinder - vol_inner_cylinder

    # 2. Solid Graphite Pebbles Volume
    vol_per_graphite_peb = (4.0 / 3.0) * math.pi * (PEBBLE_RADIUS**3)
    total_vol_graphite_pebs = num_graphite * vol_per_graphite_peb

    # 3. Fueled Pebbles Outer Shell Volume
    vol_per_fueled_shell = (4.0 / 3.0) * math.pi * (PEBBLE_RADIUS**3 - FUELED_INNER_RADIUS**3)
    total_vol_fueled_shells = num_fueled * vol_per_fueled_shell

    # Total Graphite Volume
    total_graphite = vol_reflector + total_vol_graphite_pebs + total_vol_fueled_shells

    # Print a formatted breakdown
    print("--- Graphite Volume Breakdown (cm^3) ---")
    print(f"Reflector Volume:      {vol_reflector:.2e}")
    print(f"Graphite Pebbles Vol:  {total_vol_graphite_pebs:.2e} (Count: {num_graphite})")
    print(f"Fueled Shells Vol:     {total_vol_fueled_shells:.2e} (Count: {num_fueled})")
    print(f"Total Graphite Volume: {total_graphite:.2e}\n")

    return total_graphite

def calculate_fueled_volumes_by_zone(fueled_df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups fueled pebbles by zone and calculates total UO2 and matrix volume by zone.
    Returns new dataframe with additional data
    """

    # group by zone
    zone_volumes_df = fueled_df.groupby("zone").size().reset_index(name="num_pebbles")

    # uo2 volume per pebble
    vol_per_kernel = (4.0 / 3.0) * math.pi * (KERNEL_RADIUS**3)
    uo2_vol_per_pebble = NUM_KERNELS * vol_per_kernel

    # add column with fuel volume
    zone_volumes_df["uo2_volume_cm3"] = zone_volumes_df["num_pebbles"] * uo2_vol_per_pebble

    # calc/add matrix volume
    vol_inner_sphere = (4.0 / 3.0) * math.pi * (FUELED_INNER_RADIUS**3)
    vol_per_particle = (4.0 / 3.0) * math.pi * (BUFFER_OUTER_RADIUS**3)
    matrix_vol_per_pebble = vol_inner_sphere - (NUM_KERNELS * vol_per_particle)

    zone_volumes_df["matrix_volume_cm3"] = zone_volumes_df["num_pebbles"] * matrix_vol_per_pebble

    return zone_volumes_df

def update_serpent_inp(filepath: str, graphite_vol: float, core_r: float, core_h: float, refl_th: float) -> None:
    """
    Updates the serpent input file with the calculated graphite volume and reflector dimensions.
    """

    # Read the file content
    with open(filepath, 'r') as file:
        content = file.read()

    # --- Update graphite volume ---
    # Group 1 captures 'mat graphite -1.7 vol ' (or any float density)
    # \S+ captures the existing volume string (e.g., 2.2160e+07)
    graphite_pattern = r"(mat\s+graphite\s+-?\d+(?:\.\d+)?\s+vol\s+)\S+"
    graphite_replacement = fr"\g<1>{graphite_vol:.4e}"
    content, g_count = re.subn(graphite_pattern, graphite_replacement, content)

    if g_count == 0:
        print("Warning: Could not find 'mat graphite ... vol' line to update!")
    if g_count > 1:
        print(f"Warning: Found {g_count} 'mat graphite ... vol' definitions! Updated all instances.")

    # --- Update Reflector Surface (outer_cyl) ---
    # Calculated dimensions for cylx (X-axis aligned)
    outer_r = core_r + refl_th
    x_start = -refl_th
    x_end = core_h + refl_th

    # Group 1 captures: 'surf outer_cyl cylx <y0> <z0> '
    # The remainder matches the old <r>, <x_start>, and <x_end> values
    surf_pattern = r"(surf\s+outer_cyl\s+cylx\s+\S+\s+\S+\s+)\S+\s+\S+\s+\S+"
    surf_replacement = fr"\g<1>{outer_r:<6.1f} {x_start:<6.1f} {x_end:<6.1f}"
    
    content, s_count = re.subn(surf_pattern, surf_replacement, content)

    if s_count == 0:
        print("Warning: Could not find 'surf outer_cyl cylx' definition to update!")
    elif s_count > 1:
        print(f"Warning: Found {s_count} 'surf outer_cyl cylx' definitions! Updated all instances.")

    # Save changes in-place
    with open(filepath, "w") as f:
        f.write(content)
        
def get_uo2_isotopes(enrichment: float) -> dict[str, float]:
    """Calculates UO2 isotopes including specific oxygen splits and enriched uranium."""
    u235_density = enrichment * TOTAL_U_ATOM_DENSITY
    u238_density = TOTAL_U_ATOM_DENSITY - u235_density - U236_ATOM_DENSITY - U234_ATOM_DENSITY

    return {
        "8016.09c":  0.048780,
        "8017.09c":  0.000019,
        # Intentionally resolving duplicate dict keys from original script - keeping 8016.09c definition
        "92234.09c": U234_ATOM_DENSITY,
        "92235.09c": u235_density,
        "92236.09c": U236_ATOM_DENSITY,
        "92238.09c": u238_density,
    }

def write_flow_map_json(fueled_summary_df: pd.DataFrame, filepath: str = "flow_map.json") -> None:
    """
    Generates a JSON file mapping pebble flow from top to bottom zones,
    and identifies the fresh fuel insertion zones.
    """
    path_groups = defaultdict(list)
    pattern = re.compile(r'^(\d+)([a-zA-Z]+)$')
    
    # 1. Group zones by radial path
    for row in fueled_summary_df.itertuples():
        raw_zone = str(row.zone)
        clean_zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
        
        match = pattern.match(clean_zone)
        if match:
            path_num = int(match.group(1))
            layer_let = match.group(2)
            path_groups[path_num].append(layer_let)
            
    flow_map = {}
    top_zones = []
    
    # 2. Build the directional map
    for path_num in sorted(path_groups.keys()):
        layers = sorted(path_groups[path_num]) # Sorts 'a', 'b', 'c', etc.
        
        # The first letter in the sorted list is the top zone (fresh fuel)
        top_zones.append(f"{path_num}{layers[0]}")
        
        for i in range(len(layers)):
            current_zone = f"{path_num}{layers[i]}"
            
            if i < len(layers) - 1:
                next_zone = f"{path_num}{layers[i+1]}"
                flow_map[current_zone] = next_zone
            else:
                flow_map[current_zone] = None # Discharged
                
    # 3. Create the payload
    output_data = {
        "top_zones": top_zones,
        "flow_map": flow_map
    }
    
    # 4. Write to JSON
    with open(filepath, "w") as f:
        json.dump(output_data, f, indent=4)
        
    print(f"Generated flow map in '{filepath}' with {len(top_zones)} paths and {len(flow_map)} total zones.")

# Static dictionary for the matrix isotopes
MATRIX_ISOTOPES = {
    "6000.09c": 0.085238,
    "5010.09c": 9.43e-08,
    "5011.09c": 3.79e-07,
}

def write_fuel_materials_file(summary_df: pd.DataFrame, filepath: str, enrichment: float) -> None:
    """Writes formatted UO2 and Matrix Serpent material cards for each zone."""
    uo2_isotopes = get_uo2_isotopes(enrichment)
    
    with open(filepath, "w") as f:
        for i, row in enumerate(summary_df.itertuples()):
            raw_zone = row.zone
            # Strip the 'pebble' prefix if present (e.g., 'pebble4g' becomes '4g')
            zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
            
            uo2_vol = row.uo2_volume_cm3
            matrix_vol = row.matrix_volume_cm3
            matrix_color = MATRIX_COLORS[i % len(MATRIX_COLORS)]
            
            # 1. Write UO2 Block (includes calculated zone volume)
            f.write(f"mat uo2_{zone} sum vol {uo2_vol:.2f} burn 1 rgb {UO2_RGB}\n")
            for iso_id, density in uo2_isotopes.items():
                if density < 0.00001:
                    f.write(f"  {iso_id:<9} {density:.7e}\n")
                else:
                    f.write(f"  {iso_id:<9} {density:.7f}\n")
            
            # No blank line here between UO2 and Matrix
            
            # 2. Write Matrix Block (includes calculated zone volume)
            f.write(f"mat matrix_{zone} sum vol {matrix_vol:.2f} moder grph900 6000 rgb {matrix_color}\n")
            for iso_id, density in MATRIX_ISOTOPES.items():
                if "50" in iso_id:
                    f.write(f"  {iso_id:<9} {density:.2e}\n")
                else:
                    f.write(f"  {iso_id:<9} {density:.6f}\n")
                    
            # Add atom densities comment and a blank space separating different zones
            f.write("  %atom densities\n\n")
            
    print(f"Generated UO2 and Matrix cards for {len(summary_df)} zones in '{filepath}'.")

def write_triso_particles_file(summary_df: pd.DataFrame, filepath: str) -> None:
    """Writes Serpent TRISO particle definition cards for each zone."""
    with open(filepath, "w") as f:
        f.write("% --- Dynamically Generated TRISO Particles ---\n\n")
        
        for row in summary_df.itertuples():
            raw_zone = row.zone
            zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
            
            f.write(f"particle triso_{zone}\n")
            f.write(f"  uo2_{zone} 0.02125\n")
            f.write(f"  buffer 0.0425\n")
            f.write(f"  void\n\n")
            
    print(f"Generated TRISO particle cards for {len(summary_df)} zones in '{filepath}'.")

def generate_zone_triso_files(summary_df: pd.DataFrame, template_filepath: str, output_dir: str) -> None:
    """Reads the template triso.inp and generates zone-specific files, 
    replacing 'triso', 'triso0', or any 'triso...' variant with the target universe name.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    with open(template_filepath, "r") as f:
        template_lines = f.readlines()

    for row in summary_df.itertuples():
        raw_zone = row.zone
        zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
        
        output_filename = os.path.join(output_dir, f"triso_{zone}.inp")
        target_universe = f"triso_{zone}"
        
        with open(output_filename, "w") as out_f:
            for line in template_lines:
                # \btriso\w* matches 'triso', 'triso0', 'triso123', 'triso_old', etc.
                updated_line = re.sub(r'\btriso\w*', target_universe, line)
                out_f.write(updated_line)
                
    print(f"Generated {len(summary_df)} zone-specific TRISO distribution files in '{output_dir}'.")

def update_particle_universes(summary_df: pd.DataFrame, filepath: str) -> None:
    """Modifies particle_universes.inp to include matrix cells and TRISO pbed 
    definitions for every zone, placing them beneath specific anchor lines.
    """
    with open(filepath, "r") as f:
        lines = f.readlines()
        
    new_lines = []
    
    for line in lines:
        clean_line = line.strip()
        
        # Skip any previously generated zone lines to prevent duplicates on re-runs
        if clean_line.startswith("cell inf_matrix_") or clean_line.startswith("pbed triso_"):
            continue
            
        new_lines.append(line)
        
        # 1. Anchor 1: Insert matrix cells directly beneath the helium cell
        if clean_line.startswith("cell inf_helium") and "coolant" in clean_line:
            for row in summary_df.itertuples():
                raw_zone = row.zone
                zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
                
                # Using 2 spaces for alignment matching your example
                new_lines.append(f"cell inf_matrix_{zone}  moderator_{zone}  matrix_{zone}  -inf_bkgd\n")
                
        # 2. Anchor 2: Insert TRISO pbeds directly beneath the pebble bed
        elif clean_line.startswith("pbed pebble_u") and "coolant" in clean_line:
            for row in summary_df.itertuples():
                raw_zone = row.zone
                zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
                
                new_lines.append(
                    f'pbed triso_{zone}u       moderator_{zone}  "inputs/distributions/triso_{zone}.inp"\n'
                )

    # Overwrite the file with the updated lines
    with open(filepath, "w") as f:
        f.writelines(new_lines)
        
    print(f"Updated '{filepath}' with {len(summary_df)} matrix cells and pbed definitions.")

def write_pebble_particles_file(summary_df: pd.DataFrame, filepath: str) -> None:
    """Wipes pebble_particles.inp and generates pebble particle cards 
    for the solid graphite pebbles and every fueled zone.
    """
    with open(filepath, "w") as f:
        f.write("% --- Dynamically Generated Pebble Particles ---\n\n")
        
        # 1. Define the solid Graphite Pebble first
        # (GRAPH_PEB is the variable we defined at the top of the script as "graph_peb")
        f.write(f"particle {GRAPH_PEB}\n")
        f.write(f"  graphite 3.0\n")
        f.write(f"  void\n\n")
        
        # 2. Define all the fueled pebbles
        for row in summary_df.itertuples():
            raw_zone = row.zone
            zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
            
            f.write(f"particle pebble{zone}\n")
            f.write(f"  fill triso_{zone}u 2.5\n")
            f.write(f"  graphite  3.0\n")
            f.write(f"  void\n\n")
            
    print(f"Generated pebble particle cards for {len(summary_df)} zones + 1 graphite pebble in '{filepath}'.")

def print_pebble_discharge_analysis(pebbles_df: pd.DataFrame, fueled_summary_df: pd.DataFrame) -> None:
    """
    Analyzes total core pebbles and finds the last axial zone (highest alphabetical letter)
    for each radial path to determine the discharge batch size per shift.
    """
    total_pebbles = len(pebbles_df)
    pebble_pattern = re.compile(r'(\d+)([a-zA-Z]+)')
    
    # Store path information: path_groups[path_num][layer_letter] = pebble_count
    path_groups = defaultdict(dict)

    for row in fueled_summary_df.itertuples():
        raw_zone = str(row.zone)
        # Strip 'pebble' prefix if present
        clean_zone = raw_zone.removeprefix("pebble") if raw_zone.startswith("pebble") else raw_zone
        
        match = pebble_pattern.search(clean_zone)
        if match:
            path_num = int(match.group(1))
            layer_let = match.group(2)
            path_groups[path_num][layer_let] = row.num_pebbles

    print("=" * 60)
    print(" PEBBLE BED ZONE & DISCHARGE ANALYSIS")
    print("=" * 60)
    print(f" Total Core Pebble Count: {total_pebbles:,}")
    print("-" * 60)
    print(" Final Axial Zone Counts (Discharge Batch per Path):")
    
    total_discharge_batch = 0
    # Process paths in numerical order (1, 2, 3...)
    for path_num in sorted(path_groups.keys()):
        layers = path_groups[path_num]
        # Get the final axial zone by picking the highest alphabetical letter (e.g., 'd' in ['a','b','c','d'])
        max_letter = max(layers.keys())
        count = layers[max_letter]
        total_discharge_batch += count
        
        print(f"   • Path {path_num:2d} Final Zone ({path_num}{max_letter}): {count:5d} pebbles")

    print("-" * 60)
    print(f" Total Discharge Batch per Shift Step: {total_discharge_batch:,} pebbles")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    
    # --- 1. SETUP NEW DIRECTORY STRUCTURE ---
    i = 0
    while os.path.exists(f"{MODEL_PREFIX}{i}"):
        i += 1
    
    OUT_BASE_DIR = f"{MODEL_PREFIX}{i}"
    OUT_INPUTS_DIR = os.path.join(OUT_BASE_DIR, "inputs")
    OUT_DIST_DIR = os.path.join(OUT_INPUTS_DIR, "distributions")
    
    # Create the new directory path hierarchy
    os.makedirs(OUT_DIST_DIR, exist_ok=True)
    print(f"--- Initializing Output Directory: {OUT_BASE_DIR} ---\n")

    # Define the new file paths within the newly created directory
    out_serpent_inp = os.path.join(OUT_BASE_DIR, "serpent.inp")
    out_flow_map = os.path.join(OUT_BASE_DIR, "flow_map.json")
    out_pebble_geom = os.path.join(OUT_DIST_DIR, "pebble_geom.inp")
    out_triso_template = os.path.join(OUT_DIST_DIR, "triso.inp")
    out_particle_univ = os.path.join(OUT_INPUTS_DIR, "particle_universes.inp")
    out_fuel_mat = os.path.join(OUT_INPUTS_DIR, "fuel_materials.inp")
    out_triso_part = os.path.join(OUT_INPUTS_DIR, "triso_particles.inp")
    out_pebble_part = os.path.join(OUT_INPUTS_DIR, "pebble_particles.inp")

    # --- 2. COPY SOURCE FILES TO NEW DIRECTORY ---
    # Copying existing original files to avoid overwriting them
    shutil.copy2(SOURCE_SERPENT_INP, out_serpent_inp)
    shutil.copy2(PEBGEO_FILEPATH, out_pebble_geom)
    shutil.copy2(TEMPLATE_TRISO_PATH, out_triso_template)
    shutil.copy2(PARTICLE_UNIV_PATH, out_particle_univ)

    # --- 3. RUN MODEL GENERATION ON NEW FILES ---
    # Load in pebbles from the newly copied file
    pebbles_df = load_pebble_data(out_pebble_geom)

    # separate to fueled and non-fueled pebbles
    graphite_pebbles = pebbles_df[pebbles_df["zone"] == GRAPH_PEB]
    fueled_pebbles = pebbles_df[pebbles_df["zone"] != GRAPH_PEB]

    # Calculate Graphite Volume
    total_graphite_vol = calculate_graphite_volume(
        num_graphite=len(graphite_pebbles),
        num_fueled=len(fueled_pebbles)
    )

    # Calculate Fuel Volume and Matrix Volume by Zone and add to Dataframe
    fueled_summary_df = calculate_fueled_volumes_by_zone(fueled_pebbles)

    # Print Pebble Count & Discharge Batch Analysis per Path
    print_pebble_discharge_analysis(pebbles_df, fueled_summary_df)

    # Generate the JSON flow map for the cycling script
    write_flow_map_json(fueled_summary_df, filepath=out_flow_map)

    # Update Serpent.inp with reflector thickness and graphite volume
    update_serpent_inp(
        filepath=out_serpent_inp,
        graphite_vol=total_graphite_vol,
        core_r=CORE_R,
        core_h=CORE_H,
        refl_th=REFL_TH
    )

    # Write the fuel_materials.inp file with UO2 and Matrix material cards
    write_fuel_materials_file(fueled_summary_df, out_fuel_mat, ENRICHMENT)

    # update triso_particles.inp with definitions of a triso for each zone
    write_triso_particles_file(fueled_summary_df, out_triso_part)

    # gen triso dist for each zone inside the new distribution directory
    generate_zone_triso_files(fueled_summary_df, out_triso_template, OUT_DIST_DIR)

    # Update particle_universes.inp with matrix cells and pbed definitions
    update_particle_universes(fueled_summary_df, out_particle_univ)

    # write a pebble definition for each zone
    write_pebble_particles_file(fueled_summary_df, out_pebble_part)