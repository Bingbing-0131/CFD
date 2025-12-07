import numpy as np
import matplotlib.pyplot as plt

# Parameters
k = 10  # Example iteration index
L = 1.0  # Domain length
M = 128  # Grid size

# Load the vertical velocity field
v = np.load(f"v_field_31100.npy")

# Get y-axis values
# Get y-axis values (match v.shape[0] exactly)
y = np.linspace(0, L, v.shape[0])

# Get mid-x column (centerline)
mid_x = v.shape[1] // 2 
v_centerline = -v[:, mid_x]

# Reference data from Ghia et al. (Re=400)
y_vals = [
    1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9036,0.8594,0.8047,
    0.5000, 0.2344, 0.2266, 0.1563, 0.0938, 0.0781,0.0703,
    0.0625, 0.0000
]

v_vals_re400 = [
    0.00000, -0.12146, -0.15663, -0.19254, -0.22847, -0.23287, -0.44993,
    -0.38598, 0.05186, 0.30174, 0.30203, 0.28124, 0.22965, 0.20920,
    0.19713, 0.18360, 0.00000
]

# Plot numerical result
plt.figure(figsize=(6, 5))
plt.plot(y,v_centerline, label='Simulation')

# Plot reference data points
plt.scatter(y_vals,v_vals_re400,  color='red', marker='o', label='Reference')

plt.gca()
plt.xlabel("x")
plt.ylabel("v")
plt.legend()
plt.grid(True)
plt.axis("equal")
plt.tight_layout()
plt.savefig(f"p_v_centerline_400_mid.png")
plt.show()
