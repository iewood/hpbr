import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

input_file = "/Users/isabellawood/Desktop/Research/small_pyramid/all/step001770.csv"
text_file = "pebble_geom.inp"
theta = np.radians(0) # tilt of vessel 0 for vertical designs
r_cyl = 0.75 #m vessel radius
outer_r = 0.03 #m pebble radius
h = 3.28 #m height of reactor
gap = 0.47-0.00178 #m gap between pebble top and vessel top (for vertical design)

## Read in coords
x, y, z = [], [], []

with open(input_file, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        x.append(float(row['x']))
        y.append(float(row['y']))
        z.append(float(row['z']))


# rotate to be flush with y-axis
x = np.array(x)
y_p = np.array(y)
z_p = np.array(z)

y = y_p*np.cos(theta) + z_p*np.sin(theta)
z = z_p*np.cos(theta) - y_p*np.sin(theta)

# shift to z=0
if theta == 0: z_min = z.max() - (h + gap)
if theta != 0: z_min = z.min()
z -= z_min
if theta != 0: z -= r_cyl # for tilted reactor center axis about 0

# Remove points in inlet
if (theta != 0):
    mask = ((z <= r_cyl))
    x = x[mask]
    y = y[mask]
    z = z[mask]

    y_shift = h - y.max()
    y += y_shift

# Remove points in outlet
if (theta != 0):
    mask = ((y > 0))
else:
    peb_r = np.sqrt(x**2 + y**2)
    mask = ((z > 0) & (peb_r < r_cyl))

x = x[mask]
y = y[mask]
z = z[mask]

# ensure it sits at z = 0 for vertical
if (theta == 0): 
    z_min = z.min()
    z -= z_min

# Plot to check shape at mid x
x_mid = 0
# thickness of points to include
dx = 0.12

mask = (x > x_mid - dx) & (x < x_mid + dx)

# convert to cm
x = x*100
y = y*100
z = z*100


# --- Plot ---
plt.figure(figsize=(6, 6))
plt.scatter(y[mask], z[mask], s=2, alpha=0.6)
plt.xlabel("Y")
plt.ylabel("Z")
plt.title(f"Scatter at mid-x plane (x ≈ {x_mid:.3f})")
plt.axis("equal")
plt.grid(True)
plt.show()

pebbles = np.stack((x, y, z), axis=-1)

# dcreate text file
opened = False

for peb in pebbles:

    # add entry to file
    if opened:
        with open(text_file, "a") as f:
        #                  x        y        z       r           name 
            f.write(f"\n{peb[0]:.5e} {peb[1]:.5e} {peb[2]:.5e} 3.0 pebble")
    else:
        with open(text_file, "w") as f:
        #                x        y        z       r           name 
            f.write(f"{peb[0]:.5e} {peb[1]:.5e} {peb[2]:.5e} 3.0 pebble")
        opened = True