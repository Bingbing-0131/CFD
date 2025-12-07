import numpy as np
import matplotlib.pyplot as plt

def compute_l2_errors(filename, skip=32):
    data = np.load(filename)
    u = data['u']
    x = data['x']
    y = data['y']
    H = y[-1]
    errors = []
    for i in range(skip, len(x)):
        u_profile = u[i, :]
        umax_sim = np.max(u_profile)
        u_theory = umax_sim * 4 * (y / H) * (1 - y / H)
        error = np.sum((u_profile - u_theory) ** 2)  # L2 error
        errors.append(error)
    return x[skip:], errors

# Load and compute for both resolutions
x100, errors100 = compute_l2_errors('flow_simulation_results_100.npz')
x500, errors500 = compute_l2_errors('flow_simulation_results_500.npz')

# Plot
plt.figure(figsize=(8, 5))
plt.plot(x100, errors100, label='Resolution 100', linewidth=2)
plt.plot(x500, errors500, label='Resolution 500', linewidth=2)
plt.xlabel('x')
plt.ylabel('L2 Error Sum')
plt.ylim([0, 0.2])
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("error_profile_comparison_100_500.png")
plt.show()
