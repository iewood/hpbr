import csv
import numpy as np
import matplotlib.pyplot as plt

input_file = "/Users/isabellawood/Downloads/emptying_dimpled/stepfillup.csv"
text_file = "pebble_dist.txt"
theta = np.radians(90)
r_cyl = 0.75 #m
outer_r = 0.03 #m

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

# shift to z=0 and y=0
z_min = z.min()
z -= z_min
z -= r_cyl

# remove points in inlet
mask = ((z <= r_cyl))
x = x[mask]
y = y[mask]
z = z[mask]

y_shift = 3 - y.max()
y += y_shift

# remove points in outlet
mask = ((y > 0))
x = x[mask]
y = y[mask]
z = z[mask]

# Plot to check shape at mid x
x_mid = 0
# thickness of points to include
dx = 0.06

mask = (x > x_mid - dx) & (x < x_mid + dx)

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
    # # find r section
    # r = np.sqrt(peb[0]**2 + peb[2]**2)
    # if r < r_cyl/4: rsec = 1
    # if r > r_cyl/4 and r <= r_cyl*3/4: rsec = 2
    # if r > r_cyl*3/4 and r < r_cyl: rsec = 3

    # # find theta section
    # theta = np.arctan2(peb[2],peb[0])
    # if theta > np.pi/4 and theta <= np.pi/2: tsec = 1
    # if theta > 0 and theta <= np.pi/4: tsec = 2
    # if theta > -np.pi/4 and theta <= 0: tsec = 3
    # if theta > -np.pi/2 and theta <= -np.pi/4: tsec = 4
    # if theta > -3*np.pi/4 and theta <= -np.pi/2: tsec = 5
    # if theta > -np.pi and theta <= -3*np.pi/4: tsec = 6
    # if theta > 3*np.pi/4 and theta <= np.pi: tsec = 7
    # if theta > np.pi/2 and theta <= 3*np.pi/4: tsec = 8

    # # find axial section
    # if peb[1] > 2.25 and peb[1] <= 3.00: asec = 1
    # if peb[1] > 1.50 and peb[1] <= 2.25: asec = 2
    # if peb[1] > 0.75 and peb[1] <= 1.50: asec = 3
    # if peb[1] > 0.00 and peb[1] <= 0.75: asec = 4

    # add entry to file
    if opened:
        with open(text_file, "a") as f:
        #                  x        y        z       r           name 
            f.write(f"\n{peb[0]} {peb[1]} {peb[2]} 3 1")
    else:
        with open(text_file, "w") as f:
        #                x        y        z       r           name 
            f.write(f"{peb[0]} {peb[1]} {peb[2]} 3 1")
        opened = True