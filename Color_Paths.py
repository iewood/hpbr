import numpy as np
import pandas as pd
import os


# Geometry Parameters

R = 1 # entry radius
r_peb = 0.03

nR = int(R // r_peb * 2) # num of radial divisions
nA = 8 # num of axial divisions

z_top = 5 # z value of entry
tol = r_peb # tolerance for top

# Division edges
r_edges = np.linspace(0, R, nR, endpoint=False)
a_edges = np.linspace(0, 2*np.pi, nA, endpoint=False)

# File settings
Nsteps = 10000 # last file number
dt = 10 # stride between file numbers
folder_path = "/Users/isabellawood/Downloads/2026 PebbleDEM Folders/rounded_exit/"


# Main Loop

for step in range(0, Nsteps + 1, dt):

    file = os.path.join(folder_path, f"step{step:06d}.csv")
    df = pd.read_csv(file)

    x = df["x"].values
    y = df["y"].values
    z = df["z"].values

    # Initialize locked_division once
    if locked_division is None:
        locked_division = np.full(len(df), -1, dtype=int)

        # Particles already below z_top in first file → -10
        below_top = z < z_top - tol
        locked_division[below_top] = -10

    
    # Only compute bins for active particles
    active = locked_division == -1
    if np.any(active):

        # Cylindrical coordinates
        r_active = np.sqrt(x[active]**2 + y[active]**2)
        theta_active = np.arctan2(y[active], x[active])
        theta_active[theta_active < 0] += 2*np.pi

        # Bin indices
        r_idx = np.searchsorted(r_edges, r_active, side="right") - 1
        a_idx = np.searchsorted(a_edges, theta_active, side="right") - 1

        r_idx = np.clip(r_idx, 0, nR-1)
        a_idx = np.clip(a_idx, 0, nA-1)

        # Sequential ID
        division_id_active = r_idx * nA + a_idx + 1

        # Lock at z_top
        at_top = np.abs(z[active] - z_top) < tol
        new_lock = at_top
        # Assign division IDs only for new locks
        active_indices = np.where(active)[0]
        locked_division[active_indices[new_lock]] = division_id_active[new_lock]


    # Apply locked values for all points
    df["division_id"] = locked_division
    df.to_csv(file.replace(".csv", "_tagged.csv"), index=False)

