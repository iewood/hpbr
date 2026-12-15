"""
Advances fuel one location: increments every zone index, carries depleted compositions
forward from the last kept bumat, and regenerates the TRISO distribution files.
Run inside the NEW batch directory (a copy of the previous one).
"""
import os
import re
import sys

import config as cfg


def increment_zone_number(match: re.Match) -> str:
    return f"{match.group(1)}{int(match.group(2)) + 1}"


def increment_file(filepath: str, pattern: str) -> None:
    print(f"Updating {filepath}...")
    if not os.path.exists(filepath):
        sys.exit(f"  -> ERROR: {filepath} not found!")
    regex = re.compile(pattern)
    with open(filepath) as f:
        lines = f.readlines()
    with open(filepath, "w") as f:
        for line in lines:
            f.write(regex.sub(increment_zone_number, line))
    print(f"  -> {os.path.basename(filepath)} updated.")


def get_latest_bumat_file(base_dir: str = ".") -> str | None:
    found = [(int(m.group(1)), f) for f in os.listdir(base_dir) if (m := cfg.BUMAT_RE.search(f))]
    return os.path.join(base_dir, max(found)[1]) if found else None


def parse_bumat_file(filepath: str) -> dict:
    """
    {zone: {'density': str, 'isotopes': [str]}} from 'mat uo2_<zone>...' blocks.
    Each zone is one depletion region, so it must appear exactly once.
    """
    depleted, current = {}, None
    with open(filepath) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("mat "):
                m = re.search(r"mat\s+uo2_([a-zA-Z]+\d+)", s)
                current = m.group(1) if m else None
                if current:
                    if current in depleted:
                        sys.exit(f"  -> ERROR: zone {current} appears more than once in {filepath}; "
                                 f"refusing to overwrite one region with another.")
                    depleted[current] = {"density": s.split()[2], "isotopes": []}
            elif current and not s.startswith("%"):
                depleted[current]["isotopes"].append(s)
    return depleted


def update_fuel_materials(filepath: str) -> None:
    print(f"Updating {filepath}...")
    if not os.path.exists(filepath):
        sys.exit(f"  -> ERROR: {filepath} not found!")
    latest = get_latest_bumat_file()
    if not latest:
        sys.exit(f"  -> ERROR: no {cfg.SERPENT_INPUT}.bumatN file in current directory!")
    print(f"  -> Parsing depleted isotopes from '{latest}'...")
    depleted = parse_bumat_file(latest)

    with open(filepath) as f:
        lines = f.readlines()

    def block_end(i):
        while i < len(lines) and not lines[i].startswith("mat ") and lines[i].strip() != "":
            i += 1
        return i

    new_lines, i = [], 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"mat\s+(uo2_|matrix_)([a-zA-Z]+)(\d+)", line)
        if not m:
            new_lines.append(line)
            i += 1
            continue

        mat_type, prefix, old_num = m.group(1), m.group(2), int(m.group(3))
        new_zone = f"{prefix}{old_num + 1}"
        end = block_end(i + 1)

        if mat_type == "uo2_" and new_zone in depleted:
            # Existing fuel: depleted composition from the bumat
            parts = line.split()
            tail = " ".join(parts[parts.index("vol"):]) if "vol" in parts else "burn 1 rgb 128 0 0"
            new_lines.append(f"mat uo2_{new_zone} {depleted[new_zone]['density']} {tail}\n")
            new_lines += [f"  {iso}\n" for iso in depleted[new_zone]["isotopes"]]
        else:
            # Fresh entry zone (uo2) or matrix: rename, keep the block as is
            new_lines.append(re.sub(rf"{mat_type}[a-zA-Z]+\d+", f"{mat_type}{new_zone}", line))
            new_lines += lines[i + 1:end]
        i = end

    with open(filepath, "w") as f:
        f.writelines(new_lines)
    print("  -> fuel_materials.inp updated.")


def regenerate_triso_files(geom_filepath: str, template_filepath: str, dist_dir: str) -> None:
    print("Regenerating TRISO distribution files...")
    if not os.path.exists(geom_filepath) or not os.path.exists(template_filepath):
        sys.exit("  -> ERROR: missing geometry or TRISO template file!")

    zones = set()
    with open(geom_filepath) as f:
        for line in f:
            m = re.search(r"pebble([a-zA-Z]+\d+)", line)
            if m:
                zones.add(m.group(1))

    for fn in os.listdir(dist_dir):
        if fn.startswith("triso_") and fn.endswith(".inp"):
            os.remove(os.path.join(dist_dir, fn))

    with open(template_filepath) as f:
        template = f.readlines()
    for zone in zones:
        with open(os.path.join(dist_dir, f"triso_{zone}.inp"), "w") as out:
            for line in template:
                out.write(re.sub(r"\btriso\w*", f"triso_{zone}", line))
    print(f"  -> Generated {len(zones)} TRISO distribution files.")


if __name__ == "__main__":
    print("--- Starting Material Cycle Update ---")
    increment_file(cfg.PEBGEO_FILE, r"(pebble[a-zA-Z]+)(\d+)")
    increment_file(cfg.TRISO_PARTICLES_FILE, r"((?:triso_|uo2_)[a-zA-Z]+)(\d+)")
    increment_file(cfg.PEBBLE_PARTICLES_FILE, r"((?:pebble|triso_)[a-zA-Z]+)(\d+)")
    increment_file(cfg.PARTICLE_UNIV_FILE, r"((?:inf_matrix_|moderator_|matrix_|triso_)[a-zA-Z]+)(\d+)")
    update_fuel_materials(cfg.FUEL_MATERIALS_FILE)
    regenerate_triso_files(cfg.PEBGEO_FILE, cfg.TRISO_TEMPLATE_FILE, cfg.DIST_DIR)
    print("--- Cycle Update Complete ---")
