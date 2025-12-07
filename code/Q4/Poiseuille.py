import numpy as np
import math
import copy
import matplotlib.pyplot as plt

L = 20
H = 1  # H = 2 * delta
Mx = 128
My = 128
Re = 500
dx = L/Mx
dy = H/My
c = 0.1
dt = dy * c 
iter_num = 30000
error = 1e-4
alpha = 0.8

psi = np.zeros((Mx+1, My+1))
psi_old = np.zeros((Mx+1, My+1))
omega = np.zeros((Mx+1, My+1))
omega_old = np.zeros((Mx+1, My+1))
u = np.zeros((Mx+1, My+1))
v = np.zeros((Mx+1, My+1))

# Initial conditions
u[0, 1:u.shape[1]-1] = 1
psi[:, psi.shape[1]-1] = H

# Initialize stream function at inlet
for j in range(My+1):
    psi[:,j] = j * H / My

def solve_omega():
    """Solve vorticity transport equation"""
    global omega_old
    omega_old[:, :] = omega[:, :]

    apply_vorticity_bc()
    # Interior points - vorticity transport equation
    for i in range(1, Mx):
        for j in range(1, My):
            # Convection terms
            conv_x = u[i,j] * (omega_old[i+1,j] - omega_old[i-1,j]) / (2*dx)
            conv_y = v[i,j] * (omega_old[i,j+1] - omega_old[i,j-1]) / (2*dy)
            
            # Diffusion terms
            diff_x = (omega_old[i+1,j] - 2*omega_old[i,j] + omega_old[i-1,j]) / (Re * dx * dx)
            diff_y = (omega_old[i,j+1] - 2*omega_old[i,j] + omega_old[i,j-1]) / (Re * dy * dy)
            
            # Update vorticity with explicit time stepping
            omega[i,j] = omega_old[i,j] + dt * (-conv_x - conv_y + diff_x + diff_y)
            if abs(omega[i,j])>1000:
                print(omega[i,j],i,j,omega_old[i+1,j],omega_old[i-1,j],omega_old[i,j+1],omega_old[i,j-1])
    
    # Apply boundary conditions for vorticity AFTER interior update
    

def apply_vorticity_bc():
    for i in range(Mx+1):
        omega[i,0] = 2 * psi[i,1] / (dy * dy)
        
    
    for i in range(Mx+1):
        omega[i,My] = 2 * (psi[i, My-1]  - psi[i, My]) / (dy * dy)
        
    
    # Left boundary (inlet, i=0): specified velocity profile
    for j in range(1, My):
        # For inlet with known velocity, calculate vorticity from stream function
        omega[0,j] = 2*(psi[1,j] - psi[0,j]) / (dx*dx) + (psi[0,j+1] - 2*psi[0,j] + psi[0,j-1]) / (dy*dy)
        
    
    # Right boundary (outlet, i=Mx): zero gradient
    for j in range(1,My):
        omega[Mx,j] = omega[Mx-1,j]
        #psi[Mx,j] = 2*psi[Mx-1,j]-psi[Mx-2,j]
        #print(omega[Mx,j])

def solve_psi():
    """Solve stream function Poisson equation using SOR"""
    max_iterations = 1000
    tolerance = 1e-4

    
    for iteration in range(max_iterations):
        psi_old = psi.copy()
        max_change = 0.0
        # Interior points - Poisson equation: ∇²ψ = -ω
        for i in range(1, Mx):
            for j in range(1, My):
                psi_new = ((psi_old[i+1,j] + psi_old[i-1,j]) * (dy*dy)+ 
                          (psi_old[i,j+1] + psi_old[i,j-1]) * (dx*dx) - omega[i,j]*dx*dx*dy*dy) / (2*(dx*dx) + 2*dy*dy)
                
                # Apply relaxation
                psi[i,j] = psi_new 
                
                # Track maximum change for convergence
                max_change = max(max_change, abs(psi[i,j] - psi_old[i,j]))
        
        psi[:, 0] = 0.0
    
        psi[:, My] = H
        for j in range(My):
            psi[0,j] = j * H / My
            psi[Mx,j] = 2*psi[Mx-1,j] - psi[Mx-2,j]

        # Check convergence
        if max_change < tolerance:
            break



def compute_velocity():
    """Compute velocity components from stream function"""
    # Interior points

    for i in range(1, Mx):
        for j in range(1, My):
            # u = ∂ψ/∂y
            u[i,j] = (psi[i,j+1] - psi[i,j-1]) / (2 * dy)
            # v = -∂ψ/∂x  
            v[i,j] = -(psi[i+1,j] - psi[i-1,j]) / (2*dx)
    
    u[:, 0] = 0.0
    v[:, 0] = 0.0
    
    u[:, My] = 0.0
    v[:, My] = 0.0
    
    for j in range(1, My):
        u[0, j] = 1.0  
    v[0, :] = 0.0  

    u[Mx, :] = u[Mx-1, :]
    v[Mx, :] = v[Mx-1, :]
    


    

def check_convergence():
    """Check convergence based on vorticity change"""
    return np.max(np.abs(omega - omega_old)) < error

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
    cs = ax.contourf(X, Y, vel_mag.T, levels=20, cmap='viridis')
    plt.colorbar(cs, ax=ax, label='|V|')

    # Titles and labels
    ax.set_title('Velocity Magnitude')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')

    # Layout and save
    plt.tight_layout()
    plt.savefig("test_500.png")
    #print("Saved plot to test.png")


def save_data(filename):
    """Save simulation data to file"""
    np.savez(filename, 
             psi=psi, omega=omega, u=u, v=v,
             x=np.linspace(0, L, Mx+1),
             y=np.linspace(0, H, My+1),
             Re=Re, dx=dx, dy=dy)
    print(f"Data saved to {filename}")

def main():
    """Main simulation loop"""
    print("Starting vorticity-stream function simulation...")
    print(f"Grid: {Mx+1} x {My+1}")
    print(f"Reynolds number: {Re}")
    print(f"Time step: {dt:.6f}")
    print("-" * 50)
    
    # Apply initial boundary conditions

    apply_vorticity_bc()
    
    # Main time-stepping loop
    for n in range(iter_num):
        # Store old vorticity for convergence check
        omega_old[:, :] = omega[:, :]
        apply_vorticity_bc()
        
        # Solve vorticity transport equation
        solve_omega()
        
        # Solve stream function equation
        solve_psi()
        
        # Compute velocity components
        compute_velocity()
        
        # Check convergence and output progress
        if n % 100 == 0:
            max_omega_change = np.max(np.abs(omega - omega_old))
            max_u = np.max(np.abs(u))
            max_v = np.max(np.abs(v))
            print(f"Iteration {n:5d}: Max Δω = {max_omega_change:.2e}, Max u = {max_u:.3f}, Max v = {max_v:.3f}")
            
            plot_results(n)
        
        # Check for convergence
        #if check_convergence():
        #    print(f"\nConverged at iteration {n}")
        #    print(f"Final max vorticity change: {np.max(np.abs(omega - omega_old)):.2e}")
        #    break
    
    print("\nSimulation completed!")
    
    # Final results
    plot_results()
    
    # Save data
    save_data('flow_simulation_results_500.npz')
    
    # Print some statistics
    print(f"\nFinal Statistics:")
    print(f"Max velocity magnitude: {np.max(np.sqrt(u**2 + v**2)):.4f}")
    print(f"Max vorticity: {np.max(np.abs(omega)):.4f}")
    print(f"Stream function range: [{psi.min():.4f}, {psi.max():.4f}]")

if __name__ == "__main__":
    main()