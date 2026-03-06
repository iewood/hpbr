import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file = "/Users/isabellawood/Downloads/pebble_power.txt"

df = pd.read_csv(file, sep='\s+', header=None)

df.columns = ['x', 'y', 'z', 'r', 'u', 'pow', 'err']

df['r'] = np.sqrt(df['x']**2 + df['y']**2)
df['theta'] = np.arctan2(df['y'], df['x']) # Returns values between -pi and pi

R = 0.75*100
H = 3.5*100
r_peb = 0.03*100

# setup up divisions
n_az = 3*6 # number of azimuthal divisions
n_r = round(R/(2*r_peb)) # number of radial divisions
n_ax = round(H/(2*r_peb))

# VERIFY DATA LOADED
if df.empty:
    print("Error: DataFrame is empty. Check your file path or delimiter.")
else:
    print(f"Loaded {len(df)} points.")

# Define edges strictly based on your data to ensure points fall INSIDE
r_edges = np.linspace(0, R, n_r + 1)
theta_edges = np.linspace(-np.pi, np.pi, n_az + 1)
z_edges = np.linspace(df['z'].min(), df['z'].max(), n_ax + 1)
y_edges = np.linspace(df['y'].min(), df['y'].max(), n_r*2 + 1)

def get_avg_pow(dim1, dim2, bins_list, weights):
    # We use .values to ensure we're passing numpy arrays to histogram2d
    pow_sum, x_e, y_e = np.histogram2d(dim1, dim2, bins=bins_list, weights=weights)
    counts, _, _ = np.histogram2d(dim1, dim2, bins=bins_list)
    
    # Calculate average, fill empty bins with 0 or NaN
    with np.errstate(divide='ignore', invalid='ignore'):
        result = pow_sum / counts
    return np.nan_to_num(result) # Replace NaNs with 0 for plotting

# Create the Figures
fig = plt.figure(figsize=(18, 5))

# --- PLOT 1: Top-Down (Polar) ---
avg_pow_top = get_avg_pow(df['theta'], df['r'], [theta_edges, r_edges], df['pow'])
ax1 = fig.add_subplot(131, projection='polar')
# pcolormesh needs the Transpose (.T) to align (Theta, Rad)
mesh1 = ax1.pcolormesh(theta_edges, r_edges, avg_pow_top.T, cmap='viridis', shading='auto')
ax1.set_title("Top View (Averaged over Z)")
plt.colorbar(mesh1, ax=ax1)

# --- PLOT 2: Side View (Y-Z) ---
avg_pow_side = get_avg_pow(df['y'], df['z'], [y_edges, z_edges], df['pow'])
ax2 = fig.add_subplot(132)
mesh2 = ax2.pcolormesh(y_edges, z_edges, avg_pow_side.T, cmap='viridis', shading='auto')
ax2.set_title("Side View (Y vs Z)")
plt.colorbar(mesh2, ax=ax2)

# --- PLOT 3: Unrolled (Theta-Z) ---
avg_pow_unrolled = get_avg_pow(df['theta'], df['z'], [theta_edges, z_edges], df['pow'])
ax3 = fig.add_subplot(133)
mesh3 = ax3.pcolormesh(theta_edges, z_edges, avg_pow_unrolled.T, cmap='viridis', shading='auto')
ax3.set_title("Unrolled View (Theta vs Z)")
plt.colorbar(mesh3, ax=ax3)

plt.tight_layout()
plt.show()