# Takes a CAD of the curved reactor (filled in) and pebble distribution data from the non-curved reactor and isolates all pebbles outside of the curved CAD model and writes their coordinates to a text file

import os
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import trimesh

# function to rotate about y
def rotate_point(x, z, angle_deg=-31.0):
    """Rotates a 2D coordinate (x, z) counter-clockwise."""
    theta = np.radians(angle_deg)
    
    x_new = x * np.cos(theta) - z * np.sin(theta)
    z_new = x * np.sin(theta) + z * np.cos(theta)
    
    return x_new, z_new

# parameters
pebble_bed_file = "/projects/uwhtgr/HPBR/chrono_work/Isabella/july_straight/DEMO_OUTPUT/simple_dem/Empty/step000102.csv"

# Where to save output images and text files
output_folder = "/projects/uwhtgr/HPBR/chrono_work/Isabella/Post_Processing/SerpentGen260729/"
os.makedirs(output_folder, exist_ok=True)

z_top = -0.482418 # top cutoff
z_min = -1.958 # bottom cutoff
theta = 31 # tilt angle

# image save settings
SAVE_DPI = 300
SAVE_FORMAT = "png"

# load in all pebbles
df_pebbles = pd.read_csv(pebble_bed_file, usecols=["x", "y", "z"])
print("Pebbles loaded")

# tilt
df_pebbles["x"], df_pebbles["z"] = rotate_point(
    df_pebbles["x"], 
    df_pebbles["z"], 
    angle_deg=theta 
)
print("Pebbles tilted")

# eliminate entrance and exit
# remove pebbles below z_top and above z_min
df_filtered = df_pebbles[(df_pebbles["z"] >= z_min) & (df_pebbles["z"] <= z_top)].copy()
print("Pebbles filtered")

# load mesh (Update this to your new SolidWorks filled/solid .obj file)
obj_file = "/projects/uwhtgr/HPBR/chrono_work/Isabella/data/attempt2_interior.obj" 
mesh = trimesh.load(obj_file, force='mesh')
print("Mesh loaded")

# --- MESH REPAIR BLOCK ---
print("Checking mesh watertightness...")
if not mesh.is_watertight:
    print("Mesh is not watertight. Attempting to repair...")
    mesh.process()
    mesh.fix_normals()
    if not mesh.is_watertight:
        mesh.fill_holes()
    if mesh.is_watertight:
        print("Success! Mesh is now mathematically watertight.")
    else:
        print("WARNING: Mesh is still not watertight after repairs.")
else:
    print("Mesh is already watertight!")
# -------------------------

# apply rotation to mesh points
theta_rad = np.radians(theta)
rot_matrix = np.array([
    [np.cos(theta_rad), 0, -np.sin(theta_rad), 0],
    [0,                 1,  0,                 0],
    [np.sin(theta_rad), 0,  np.cos(theta_rad), 0],
    [0,                 0,  0,                 1]
])

mesh.apply_transform(rot_matrix)
print("Mesh rotated")

# separate pebbles in df_filtered into those inside and outside mesh
print("Calculating inside/outside intersections in batches...")
points = df_filtered[['x', 'y', 'z']].to_numpy()

# Process in chunks to prevent Out-of-Memory (OOM) errors on the HPC
chunk_size = 10000
is_inside_list = []

for i in range(0, len(points), chunk_size):
    print(f"  Processing chunk {i} to {min(i + chunk_size, len(points))} out of {len(points)}...")
    chunk = points[i:i + chunk_size]
    chunk_result = mesh.contains(chunk)
    is_inside_list.extend(chunk_result)

is_inside = np.array(is_inside_list)

inside_pebbles = df_filtered[is_inside].copy()
corner_pebbles = df_filtered[~is_inside].copy()

print(f"Inside pebbles: {len(inside_pebbles)}")
print(f"Corner (outside/grey) pebbles: {len(corner_pebbles)}")

# --- TRANSLATION BLOCK ---
print("Applying translations to shift pebbles...")
# Find the global boundaries across all filtered pebbles
min_x = df_filtered["x"].min()
min_z = df_filtered["z"].min()
max_z = df_filtered["z"].max()

# Calculate X shift to place the minimum exactly at 0.03
x_shift = 0.03 - min_x

# Calculate Z shift to center the bounding box at z=0
mid_z = (min_z + max_z) / 2.0
z_shift = -mid_z

print(f"  Shifting X by {x_shift:.4f}")
print(f"  Shifting Z by {z_shift:.4f}")

# Apply shifts to both datasets
inside_pebbles["x"] += x_shift
inside_pebbles["z"] += z_shift

corner_pebbles["x"] += x_shift
corner_pebbles["z"] += z_shift
# -------------------------

# --- EXPORT GREY PEBBLES FOR PATH 10 ---
print("Exporting grey pebble coordinates...")
txt_output_path = os.path.join(output_folder, "graphite_pebbles.txt")
corner_pebbles[["x", "y", "z"]].to_csv(txt_output_path, sep=" ", index=False)
print(f"Successfully saved {len(corner_pebbles)} grey pebbles to: {txt_output_path}")
# ----------------------------------------

# plot to check all filtered pebbles colored by location
print("Generating final 2D scatter plot...")
fig, ax = plt.subplots(figsize=(10, 8))

# Plot corner/outside pebbles as grey FIRST so they fall to the background
ax.scatter(corner_pebbles["x"], corner_pebbles["z"], 
           s=2, alpha=0.5, c="grey", marker="o", label="Corner (Outside)")

# Plot inside pebbles as pink
ax.scatter(inside_pebbles["x"], inside_pebbles["z"], 
           s=2, alpha=0.5, c="pink", marker="o", label="Inside")

ax.set_aspect('equal', adjustable='box')
ax.set_xlabel("X")
ax.set_ylabel("Z")
ax.legend(loc='center left', bbox_to_anchor=(1.05, 0.5))
plt.tight_layout()

# save plot of both sets of pebbles
save_path = os.path.join(output_folder, f"pebble_mesh_classification.{SAVE_FORMAT}")
plt.savefig(save_path, dpi=SAVE_DPI, format=SAVE_FORMAT)
plt.close(fig)

print(f"Plot successfully saved to: {save_path}")