import numpy as np
import matplotlib.pyplot as plt

# Parameters
k = 10  # example frame index
L = 1.0  # domain length (adjust as needed)
M = 128  # number of grid points in one direction (adjust as needed)

# Load the saved fields
u = np.load(f"u_field_31100.npy")
v = np.load(f"v_field_31100.npy")

# Average u and v to cell centers for plotting
U = (u[:, :-1] + u[:, 1:]) / 2
V = (v[:-1, :] + v[1:, :]) / 2

# Create meshgrid for plotting
x = np.linspace(0, L, M)
X, Y = np.meshgrid(x, x)

# Plot streamlines with y-axis inverted
plt.figure(figsize=(8, 6))
plt.streamplot(X, Y, U.T, V.T)
plt.gca().invert_yaxis()  # Invert the y-axis
#plt.title("2D Velocity Streamlines (Taichi)")
plt.xlabel("X")
plt.ylabel("Y")
plt.axis("equal")
plt.savefig(f"p_loaded_streamlines_400_mid.png")
plt.show()
