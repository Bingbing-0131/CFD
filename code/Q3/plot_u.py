import numpy as np
import matplotlib.pyplot as plt

# Parameters
k = 10  # Example iteration index
L = 1.0  # Domain length
M = 128  # Grid size

# Load the vertical velocity field
v = np.load(f"u_field_31100.npy")

# Get y-axis values
# Get y-axis values (match v.shape[0] exactly)
y = np.linspace(L, 0, v.shape[1])

# Get mid-x column (centerline)
mid_x = v.shape[1] // 2 
v_centerline = v[mid_x, :]

# Reference data from Ghia et al. (Re=400)
y_vals = [
    1.0000, 0.9766,0.9688, 0.9609, 0.9531, 0.8516, 0.7344,0.6172,
    0.5000, 0.4531, 0.2831, 0.1719, 0.1016, 0.0703,0.0625,
    0.0547, 0.0000
]

v_vals_re400 = [
    1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256,
    0.02135, -0.114777, -0.17119, -0.32726, -0.24299, -0.14612, -0.10338,
    -0.09266, -0.08186, 0.00000
]

# Plot numerical result
plt.figure(figsize=(6, 5))
plt.plot(v_centerline, y,label='Simulation')

# Plot reference data points
plt.scatter(v_vals_re400, y_vals, color='red', marker='o', label='Reference')

plt.gca()
plt.xlabel("x")
plt.ylabel("u")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"p_u_centerline_400_mid.png")
plt.show()
