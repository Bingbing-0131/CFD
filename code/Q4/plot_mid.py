import numpy as np
import matplotlib.pyplot as plt

# Load the saved simulation data
data = np.load('flow_simulation_results_100.npz')
u = data['u']
v = data['v']
x = data['x']
y = data['y']
L = x[-1]
H = y[-1]  # 通道高度 H

# Find the index closest to x = 3/4 * L
x_target = 0.25 * L
i = np.argmin(np.abs(x - x_target))

# Extract numerical velocity profile along y at x ≈ 3/4L
u_profile = u[i, :]
v_profile = v[i, :]

# Compute theoretical Poiseuille profile (fully-developed channel flow)
# Normalize y to go from 0 to H
# For comparison, scale max u to match max in simulation at this section
y_norm = y  # y already from 0 to H
umax_sim = np.max(u_profile)
u_theory = umax_sim * 4 * (y_norm / H) * (1 - y_norm / H)  # Parabolic profile u(y)

# Plot the velocity components and theoretical solution
plt.figure(figsize=(8, 5))
plt.plot(u_profile, y, label='Numerical u', linewidth=2)
plt.plot(u_theory, y, 'k--', label='Poiseuille Theory', linewidth=2)
plt.xlabel('Velocity')
plt.ylabel('y')
#plt.title(f'Velocity Profile at x ≈ {x[i]:.2f} (3/4 L)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("velocity_profile_x_3_4_with_theory_100.png")
plt.show()
