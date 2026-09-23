import os
import re
import sys

# --- Relative File Paths (Executed inside the Batch directory) ---
INPUTS_DIR = "inputs"
DIST_DIR = os.path.join(INPUTS_DIR, "distributions")

PEBGEO_FILE = os.path.join(DIST_DIR, "pebble_geom.inp")
TRISO_TEMPLATE_FILE = os.path.join(DIST_DIR, "triso.inp")
TRISO_PARTICLES_FILE = os.path.join(INPUTS_DIR, "triso_particles.inp")
PEBBLE_PARTICLES_FILE = os.path.join(INPUTS_DIR, "pebble_particles.inp")
PARTICLE_UNIV_FILE = os.path.join(INPUTS_DIR, "particle_universes.inp")
FUEL_MATERIALS_FILE = os.path.join(INPUTS_DIR, "fuel_materials.inp")


def increment_zone_number(match: re.Match) -> str:
    """Generic regex callback that takes (prefix, number) and returns prefix + (number + 1)."""
    prefix = match.group(1)
    number = int(match.group(2))
    return f"{prefix}{number + 1}"


def update_pebble_geom(filepath: str) -> None:
    """Reads pebble_geom.inp, increments zone numbers for fueled pebbles, and overwrites."""
    print(f"Updating {filepath}...")
    if not os.path.exists(filepath):
        print(f"  -> ERROR: {filepath} not found!")
        sys.exit(1)

    with open(filepath, "r") as f:
        lines = f.readlines()

    pattern = re.compile(r"(pebble[a-zA-Z]+)(\d+)")

    with open(filepath, "w") as f:
        for line in lines:
            f.write(pattern.sub(increment_zone_number, line))

    print("  -> pebble_geom.inp updated successfully.")


def update_triso_particles(filepath: str) -> None:
    """Reads triso_particles.inp, increments zone numbers for triso and uo2 definitions, and overwrites."""
    print(f"Updating {filepath}...")
    if not os.path.exists(filepath):
        print(f"  -> ERROR: {filepath} not found!")
        sys.exit(1)

    with open(filepath, "r") as f:
        lines = f.readlines()

    pattern = re.compile(r"((?:triso_|uo2_)[a-zA-Z]+)(\d+)")

    with open(filepath, "w") as f:
        for line in lines:
            f.write(pattern.sub(increment_zone_number, line))

    print("  -> triso_particles.inp updated successfully.")


def update_pebble_particles(filepath: str) -> None:
    """Reads pebble_particles.inp, increments zone numbers for pebble definitions and TRISO fills, and overwrites."""
    print(f"Updating {filepath}...")
    if not os.path.exists(filepath):
        print(f"  -> ERROR: {filepath} not found!")
        sys.exit(1)

    with open(filepath, "r") as f:
        lines = f.readlines()

    pattern = re.compile(r"((?:pebble|triso_)[a-zA-Z]+)(\d+)")

    with open(filepath, "w") as f:
        for line in lines:
            f.write(pattern.sub(increment_zone_number, line))

    print("  -> pebble_particles.inp updated successfully.")


def update_particle_universes(filepath: str) -> None:
    """Reads particle_universes.inp and increments all zone numbers including distribution paths."""
    print(f"Updating {filepath}...")
    if not os.path.exists(filepath):
        print(f"  -> ERROR: {filepath} not found!")
        sys.exit(1)

    with open(filepath, "r") as f:
        lines = f.readlines()

    pattern = re.compile(r"((?:inf_matrix_|moderator_|matrix_|triso_)[a-zA-Z]+)(\d+)")

    with open(filepath, "w") as f:
        for line in lines:
            f.write(pattern.sub(increment_zone_number, line))

    print("  -> particle_universes.inp updated successfully.")


def get_latest_bumat_file(base_dir: str = ".") -> str | None:
    """Finds the serpent.inp.bumatX file with the highest numerical suffix in the batch directory."""
    bumat_files = [f for f in os.listdir(base_dir) if re.match(r"serpent\.inp\.bumat\d+$", f)]
    if not bumat_files:
        return None

    # Sort files numerically by the trailing integer step index
    bumat_files.sort(key=lambda x: int(re.search(r"\d+$", x).group()))
    return os.path.join(base_dir, bumat_files[-1])


def parse_bumat_file(filepath: str) -> dict:
    """
    Extracts depleted fuel materials and total densities from the latest .bumat file.
    Returns: { 'A2': { 'density': '7.32545...E-02', 'isotopes': ['1001.09c  1.028...E-12', ...] } }
    """
    depleted = {}
    with open(filepath, "r") as f:
        lines = f.readlines()

    current_zone = None
    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue

        # Look for fuel material header: 'mat uo2_A2ptriso_A2r1 7.32545...E-02 vol...'
        if line_str.startswith("mat "):
            match = re.search(r"mat\s+uo2_([a-zA-Z]+\d+)", line_str)
            if match:
                current_zone = match.group(1)
                parts = line_str.split()
                # Token index 2 is the total atomic density in Serpent .bumat files
                density = parts[2]
                depleted[current_zone] = {"density": density, "isotopes": []}
            else:
                current_zone = None

        # Collect depleted isotope lines for the active fuel zone
        elif current_zone and not line_str.startswith("%"):
            depleted[current_zone]["isotopes"].append(line_str)

    return depleted


def update_fuel_materials(filepath: str) -> None:
    """
    Reads fuel_materials.inp, increments zone numbers, injects depleted isotopes 
    from the latest bumat file for existing zones, and retains fresh fuel definitions 
    for new entry subzones.
    """
    print(f"Updating {filepath}...")

    if not os.path.exists(filepath):
        print(f"  -> ERROR: {filepath} not found!")
        sys.exit(1)

    latest_bumat = get_latest_bumat_file()
    if not latest_bumat:
        print("  -> ERROR: No serpent.inp.bumatX file found in current directory!")
        sys.exit(1)

    print(f"  -> Parsing depleted isotopes from '{latest_bumat}'...")
    depleted_data = parse_bumat_file(latest_bumat)

    with open(filepath, "r") as f:
        lines = f.readlines()

    new_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]

        # Match block headers for uo2_ or matrix_
        mat_match = re.match(r"mat\s+(uo2_|matrix_)([a-zA-Z]+)(\d+)", line)
        if mat_match:
            mat_type = mat_match.group(1)       # 'uo2_' or 'matrix_'
            prefix = mat_match.group(2)         # e.g., 'A'
            old_num = int(mat_match.group(3))   # e.g., 1
            new_zone = f"{prefix}{old_num + 1}" # e.g., 'A2'

            # --- Handle UO2 Fuel Materials ---
            if mat_type == "uo2_":
                # Check if depleted material data exists for this zone
                if new_zone in depleted_data:
                    density = depleted_data[new_zone]["density"]

                    # Extract volume, burn, and RGB formatting from original header
                    parts = line.split()
                    vol_idx = parts.index("vol") if "vol" in parts else -1
                    if vol_idx != -1:
                        tail = " ".join(parts[vol_idx:])
                        new_lines.append(f"mat uo2_{new_zone} {density} {tail}\n")
                    else:
                        new_lines.append(f"mat uo2_{new_zone} {density} burn 1 rgb 128 0 0\n")

                    # Write depleted isotopes from the bumat file
                    for iso in depleted_data[new_zone]["isotopes"]:
                        new_lines.append(f"  {iso}\n")
                else:
                    # New top zone (fresh fuel entry) -> retains fresh fuel header and isotopes
                    new_line = re.sub(r"uo2_[a-zA-Z]+\d+", f"uo2_{new_zone}", line)
                    new_lines.append(new_line)

                    i += 1
                    while i < len(lines) and not lines[i].startswith("mat ") and lines[i].strip() != "":
                        new_lines.append(lines[i])
                        i += 1
                    continue

                # Fast-forward past old isotopes in source file
                i += 1
                while i < len(lines) and not lines[i].startswith("mat ") and lines[i].strip() != "":
                    i += 1
                continue

            # --- Handle Matrix Materials (Identical & Unchanging) ---
            elif mat_type == "matrix_":
                new_line = re.sub(r"matrix_[a-zA-Z]+\d+", f"matrix_{new_zone}", line)
                new_lines.append(new_line)

                i += 1
                while i < len(lines) and not lines[i].startswith("mat ") and lines[i].strip() != "":
                    new_lines.append(lines[i])
                    i += 1
                continue

        else:
            new_lines.append(line)
            i += 1

    with open(filepath, "w") as f:
        f.writelines(new_lines)

    print("  -> fuel_materials.inp updated successfully.")


def regenerate_triso_files(geom_filepath: str, template_filepath: str, dist_dir: str) -> None:
    """Deletes old TRISO distribution files and regenerates new ones matching the active zones."""
    print("Regenerating TRISO distribution files...")

    if not os.path.exists(geom_filepath) or not os.path.exists(template_filepath):
        print("  -> ERROR: Missing geometry or TRISO template file!")
        sys.exit(1)

    # 1. Gather all active zones from the updated pebble_geom.inp
    active_zones = set()
    pattern = re.compile(r"pebble([a-zA-Z]+\d+)")
    with open(geom_filepath, "r") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                active_zones.add(match.group(1))

    # 2. Clear old triso_*.inp distribution files
    for filename in os.listdir(dist_dir):
        if filename.startswith("triso_") and filename.endswith(".inp"):
            os.remove(os.path.join(dist_dir, filename))

    # 3. Create fresh triso_ZONE.inp files from the template
    with open(template_filepath, "r") as f:
        template_lines = f.readlines()

    for zone in active_zones:
        out_filename = os.path.join(dist_dir, f"triso_{zone}.inp")
        target_universe = f"triso_{zone}"

        with open(out_filename, "w") as out_f:
            for line in template_lines:
                updated_line = re.sub(r"\btriso\w*", target_universe, line)
                out_f.write(updated_line)

    print(f"  -> Cleared old files and generated {len(active_zones)} new TRISO distribution files.")


if __name__ == "__main__":
    print("--- Starting Material Cycle Update ---")

    # 1. Update zone indices across core input files
    update_pebble_geom(PEBGEO_FILE)
    update_triso_particles(TRISO_PARTICLES_FILE)
    update_pebble_particles(PEBBLE_PARTICLES_FILE)
    update_particle_universes(PARTICLE_UNIV_FILE)

    # 2. Rebuild fuel materials using depleted isotopes from the latest .bumat file
    update_fuel_materials(FUEL_MATERIALS_FILE)

    # 3. Regenerate TRISO distributions for the new active zones
    regenerate_triso_files(PEBGEO_FILE, TRISO_TEMPLATE_FILE, DIST_DIR)

    print("--- Cycle Update Complete ---")