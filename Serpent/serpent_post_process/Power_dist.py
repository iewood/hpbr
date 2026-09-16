import os
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Path to your pebble power output file for a specific burnup step
POWER_FILE = "/projects/uwhtgr/HPBR/serpent/Isabella/basic_flow_model_test/inputs/distributions/pebble_geom.inp_pow0.m" 
OUTPUT_DIR = "./processed_plots"

# Y-slice tolerance for the XZ plane cut (pebbles within +/- Y_TOLERANCE of Y=0)
Y_TOLERANCE = 5.0  # in cm (adjust based on pebble radius/density)

# ==============================================================================
# SCRIPT
# ==============================================================================
def parse_pebble_pow_file(filepath):
    """
    Parses Serpent pbed power output file.
    Extracts x, y, z, power, power_density, and relative error.
    """
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if not line or line.startswith(('%', '#', '//')):
                continue
            
            # Split numerical values
            parts = line.split()
            try:
                # Typical format: x, y, z, power (W), power_density (W/cm3), rel_err
                nums = [float(p) for p in parts]
                if len(nums) >= 4:
                    data.append(nums)
            except ValueError:
                continue

    return np.array(data)

def generate_power_plots():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not os.path.exists(POWER_FILE):
        print(f"Error: File '{POWER_FILE}' not found. Please verify the path.")
        return

    raw_data = parse_pebble_pow_file(POWER_FILE)
    if len(raw_data) == 0:
        print("Error: No data extracted from the power file.")
        return

    # Extract columns (assuming x, y, z, power, ...)
    x = raw_data[:, 0]
    y = raw_data[:, 1]
    z = raw_data[:, 2]
    power = raw_data[:, 3]

    # Filter pebbles near Y = 0 for the XZ centerline slice
    mask = np.abs(y) <= Y_TOLERANCE
    x_slice = x[mask]
    z_slice = z[mask]
    power_slice = power[mask]

    print(f"Total pebbles: {len(x)}")
    print(f"Pebbles in XZ slice (|y| <= {Y_TOLERANCE} cm): {len(x_slice)}")

    # --------------------------------------------------------------------------
    # PLOT 1: Discrete Pebble Scatter Heatmap (XZ Plane)
    # --------------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    sc = plt.scatter(x_slice, z_slice, c=power_slice, cmap='inferno', s=35, edgecolors='none')
    cbar = plt.colorbar(sc)
    cbar.set_label('Pebble Power [W]', fontsize=12)

    plt.title(f'Pebble Power Distribution (XZ Plane, Y ≈ 0 cm)', fontsize=14, pad=12)
    plt.xlabel('X Coordinate [cm]', fontsize=12)
    plt.ylabel('Z Coordinate [cm]', fontsize=12)
    plt.axis('equal')  # Preserves 1:1 physical aspect ratio
    plt.grid(True, linestyle='--', alpha=0.4)
    
    scatter_out = os.path.join(OUTPUT_DIR, "pebble_power_scatter_xz.png")
    plt.savefig(scatter_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {scatter_out}")

    # --------------------------------------------------------------------------
    # PLOT 2: Interpolated Continuous Contour Heatmap (XZ Plane)
    # --------------------------------------------------------------------------
    # Build uniform grid for interpolation
    grid_x, grid_z = np.mgrid[
        x_slice.min():x_slice.max():300j,
        z_slice.min():z_slice.max():300j
    ]

    # Cubic grid interpolation
    grid_power = griddata((x_slice, z_slice), power_slice, (grid_x, grid_z), method='cubic')

    plt.figure(figsize=(10, 6))
    contour = plt.contourf(grid_x, grid_z, grid_power, levels=50, cmap='inferno')
    cbar = plt.colorbar(contour)
    cbar.set_label('Interpolated Pebble Power [W]', fontsize=12)

    plt.title(f'Contour Power Heatmap (XZ Plane, Y ≈ 0 cm)', fontsize=14, pad=12)
    plt.xlabel('X Coordinate [cm]', fontsize=12)
    plt.ylabel('Z Coordinate [cm]', fontsize=12)
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.3)

    contour_out = os.path.join(OUTPUT_DIR, "pebble_power_contour_xz.png")
    plt.savefig(contour_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {contour_out}")

if __name__ == "__main__":
    generate_power_plots()