import numpy as np
import matplotlib.pyplot as plt


data = np.load('flow_simulation_results_100.npz')
u = data['u']
v = data['v']
x = data['x']
y = data['y']
L = x[-1]
H = y[-1]  # 通道高度 H
Mx=128
My=128

def plot_results(iteration=None):
    """Plot simulation results"""
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)

    # Create coordinate grids
    x = np.linspace(0, L, Mx+1)
    y = np.linspace(0, H, My+1)
    X, Y = np.meshgrid(x, y)

    # Velocity magnitude
    vel_mag = u
    print(f"Sample velocity at (0,2): u = {u[50,My]:.4f}")

    # Plot filled contours
    cs = ax.contourf(X, Y, vel_mag.T, levels=100, cmap='viridis')
    plt.colorbar(cs, ax=ax, label='|V|')

    # Titles and labels
    ax.set_title('Velocity Magnitude')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')

    # Layout and save
    plt.tight_layout()
    plt.savefig("test_100_equal.png")
    print("Saved plot to test.png")
plot_results()