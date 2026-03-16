# Counts the number of frames (csv files) each pebble
# is within region A given by a radius (r) or a minimum z_min
# given that the pebble starts at a certain level z_top ± z_tol
# and eventually leaves region A
# this is then turned into a 2D heatmap in x-y
# based on the x,y location of the pebble
# when it is at z=z_top

#Count residence time from entry for tilted reactor

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ------------- Settings ----------------
input_folder = "/Users/isabellawood/Downloads/rounded_exit"

# define Region A using values of straightneed reactor
z_min = -1.12 # bottom of reactor
z_top = 0.54 # starting layer
z_tol = 0.06 # tolerance for distance from z_top to be considered at the top

# set parameters for valid pebbles and frames
row_start = 0 # first pebbles to start at the top
row_end   = 110031 # last pebbles to reasonably exit
frame0 = 0 # first relevent frame (by file name)
frameN = 16500 # last relevent frame (by file name) (between 9800 and 13000)
dt = 5 # change in ending number between frames


#straighten reactor
def core_filter(y, z, theta=31):
    # assuming a rotation about the x-axis where theta is angle above the y-axis

    theta = theta*np.pi/180

    y_p = np.array(y)
    z_p = np.array(z)

    y = y_p*np.cos(theta) + z_p*np.sin(theta)
    z = z_p*np.cos(theta) - y_p*np.sin(theta)

    return y, z

def inside_region(x, y, z, z_min):
    y, z = core_filter(y, z)
    return (z >= z_min and z <= z_top)

# ------------- Create List of Pebbles that Begin in Region A ----------------

filename = f'step{frame0:06d}.csv'
filepath = os.path.join(input_folder, filename)
print(f"Core1 pebbles chosen from {filename}")

nrows = row_end - row_start
df = pd.read_csv(filepath,
                 skiprows=range(1, row_start+1),  # skip header + rows up row_start
                 nrows=nrows, # only go up to row_end
                 usecols=["x", "y", "z"])

# Add a particle_id column
df.insert(0, "particle_id", range(row_start, row_start + len(df)))

core1_stuck = set()

for row in df.itertuples(index=False, name=None):
    particle_id, x, y, z = row
    if inside_region(x, y, z, z_min):
        core1_stuck.add(particle_id)

# ------------- Build List of Valid Pebbles ----------------

# Valid pebbles considered to be those that exit by frameN

filename = f'step{frameN:06d}.csv'
filepath = os.path.join(input_folder, filename)
print(f"Valid pebbles chosen from {filename}")

nrows = row_end - row_start
df = pd.read_csv(filepath,
                 skiprows=range(1, row_start+1),  # skip header + rows up row_start
                 nrows=nrows, # only go up to row_end
                 usecols=["x", "y", "z"])

# Add a particle_id column
df.insert(0, "particle_id", range(row_start, row_start + len(df)))

candidates = set()
# loop through pebbles to find which have exited
for row in df.itertuples(index=False, name=None):
    particle_id, x, y, z = row
    if not inside_region(x, y, z, z_min):
        if particle_id not in core1_stuck:
            candidates.add(particle_id)
        if particle_id in core1_stuck:
            core1_stuck.remove(particle_id) #remove core1 pebbles that exit
        
# ------------- Initialize Pebble State Dataframe ----------------
states = {}

for pebble_id in candidates:
    states[pebble_id] = {
        "started": False,
        "exited": False,
        "frames_inside": 0,
        "x_top": None,
        "y_top": None
    }

results = []   # to hold final tuples (id, x_top, y_top, frames_inside)

# ------------- Iterate over Frames to Count Residence Time ----------------

i = frame0
while i <= frameN:
    filename = f'step{i:06d}.csv'
    filepath = os.path.join(input_folder, filename)

    df = pd.read_csv(
        filepath,
        skiprows=range(1, row_start+1),
        nrows=row_end - row_start,
        usecols=["x", "y", "z"]
        )
    # Add a particle_id column
    df.insert(0, "particle_id", range(row_start, row_start + len(df)))

    # filter to only pebbles that exit
    df = df[df["particle_id"].isin(candidates)]

    # iterate through every pebble in filei
    for row in df.itertuples(index=False, name=None):
        pid, x, y, z = row

        st = states[pid] # grab current state information on pebble

        if st["started"] == False: # has the pebbles already passed z_top
            if (abs(z - z_top) <= z_tol) and  inside_region(x, y, z, z_min): # if not is it now at z_top
                st["started"] = True

                # mark starting location
                st["x_top"] = x
                st["y_top"] = y

                st["frames_inside"] = 1
        
        # if the pebble previously reached z_top, increase frames_inside and check if exit
        elif st["started"] == True:
            if inside_region(x, y, z, z_min):
                st["frames_inside"] += 1

            else: # add exited pebbles to results
                results.append((pid, st["x_top"], st["y_top"], st["frames_inside"]))
                candidates.discard(pid) # stop checking this pebble
                del states[pid]
    
    i += dt # next frame

print(f"Number of pebbles in results: {len(results)}")

# ------------- Print Results ----------------

results_df = pd.DataFrame(results, columns=["particle_id", "x_top", "y_top", "frames_inside"])

# print min and max not including "stuck" pebbles
max_row = results_df.loc[results_df["frames_inside"].idxmax()]
print(f"MAX frames is {max_row['frames_inside']}")

# Pebble with minimum frames_inside
min_row = results_df.loc[results_df["frames_inside"].idxmin()]
print(f"MIN frames is {min_row['frames_inside']}")

# Number of stuck pebbles
print(f"Initial Pebbles that Never Exit: {len(core1_stuck)}")

# ------------- Visualize Results ----------------

# Plot core1 stuck pebbles
filename = f'step{frame0:06d}.csv'
filepath = os.path.join(input_folder, filename)
df = pd.read_csv(
        filepath,
        skiprows=range(1, row_start+1),
        nrows=row_end - row_start,
        usecols=["x", "y", "z"]
        )
# Add a particle_id column
df.insert(0, "particle_id", range(row_start, row_start + len(df)))

# filter to only pebbles that stay inside throughout
df = df[df["particle_id"].isin(core1_stuck)]

# Create a figure and a 3D axis
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Create the scatter plot
ax.scatter(
    df["x"], df["y"], df["z"],
    c='b',
    marker='o',
    alpha=0.5,
    s=12
)
ax.view_init(elev=0, azim=180)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_aspect('equal')

plt.show()

# Plotting pebbles by frames_inside at time frame_plot
frame_plot = 10000 # frame to plot from

filename = f'step{frame_plot:06d}.csv'
filepath = os.path.join(input_folder, filename)

df_plot = pd.read_csv(
    filepath,
    usecols=["x", "y", "z"]
)

# Add particle_id for entire file
df_plot.insert(0, "particle_id", range(len(df_plot)))

# Initialize column with NaN
df_plot["frames_inside"] = np.nan

# Create a lookup dictionary from results_df
frames_lookup = dict(
    zip(results_df["particle_id"], results_df["frames_inside"])
)

# Loop over df_plot rows and assign frames_inside if present
for i, pid in enumerate(df_plot["particle_id"]):
    if pid in frames_lookup:
        df_plot.at[i, "frames_inside"] = frames_lookup[pid]

# Remove particles that do not have frames_inside
df_vis = df_plot.dropna(subset=["frames_inside"])

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# cut in half by x
x_mid = 0
# thickness of points to include

mask = (df_vis["x"] > x_mid)

sc = ax.scatter(
    df_vis["x"][mask],
    df_vis["y"][mask],
    df_vis["z"][mask],
    c=df_vis["frames_inside"][mask],
    cmap="viridis_r",
    s=8,
    alpha=0.5,
    edgecolors='none'
)

# Colorbar
cbar = plt.colorbar(sc, ax=ax, pad=0.1)
cbar.set_label("Frames Inside")

# Labels and view
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_aspect('equal')

ax.view_init(elev=0, azim=180)
ax.set_aspect('equal')

plt.show()
