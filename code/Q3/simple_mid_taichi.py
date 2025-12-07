import taichi as ti
import numpy as np
import matplotlib.pyplot as plt

ti.init(arch=ti.gpu)  # or ti.cpu

# Parameters
L = 1.0
u0 = 1.0
M = 128
dt = 2e-3
Re = 400
dx = L / (M - 1)
epsilon = 1e-7
Max_Iteration = 200000
Max_Inner_Iter = 10000
converged = ti.field(dtype=ti.i32, shape=())


# Fields
u = ti.field(dtype=ti.f32, shape=(M, M + 1))
v = ti.field(dtype=ti.f32, shape=(M + 1, M))
p = ti.field(dtype=ti.f32, shape=(M - 1, M - 1))

u_new = ti.field(dtype=ti.f32, shape=(M, M + 1))
v_new = ti.field(dtype=ti.f32, shape=(M + 1, M))
u_previous = ti.field(dtype=ti.f32, shape=(M, M + 1))
v_previous = ti.field(dtype=ti.f32, shape=(M + 1, M))
p_new = ti.field(dtype=ti.f32, shape=(M - 1, M - 1))

ap0 = ti.field(dtype=ti.f32, shape=(M, M + 1))
am0 = ti.field(dtype=ti.f32, shape=(M, M + 1))
app0 = ti.field(dtype=ti.f32, shape=(M, M + 1))
apm = ti.field(dtype=ti.f32, shape=(M, M + 1))
app = ti.field(dtype=ti.f32, shape=(M, M + 1))

b0p = ti.field(dtype=ti.f32, shape=(M + 1, M))
bmp = ti.field(dtype=ti.f32, shape=(M + 1, M))
bpp = ti.field(dtype=ti.f32, shape=(M + 1, M))
b0m = ti.field(dtype=ti.f32, shape=(M + 1, M))
b0pp = ti.field(dtype=ti.f32, shape=(M + 1, M))

alpha_u = ti.field(dtype=ti.f32,shape = (M-1,M+1))

alpha_v = ti.field(dtype=ti.f32, shape=(M, M))

beta_v = ti.field(dtype=ti.f32, shape=(M + 1, M - 1))

beta_u = ti.field(dtype=ti.f32, shape=(M, M))



pp = ti.field(dtype=ti.f32, shape=(M + 1, M + 1))
pp_new = ti.field(dtype=ti.f32, shape=(M + 1, M + 1))

@ti.kernel
def init():
    for i in range(M):
        u[i, 0] = 2 * u0 - u[i, 1]      # Left boundary
    
@ti.kernel 
def apply_bc():
    for i in range(M):
        u_new[i, 0] = 2 * u0 - u_new[i, 1]    # Left boundary
        u_new[i, M] = -u_new[i, M-1]          # Right boundary
    for i in range(M):
        v_new[0, i] = -v_new[1, i]            # Bottom boundary
        v_new[M, i] = -v_new[M-1, i]          # Top boundary

@ti.kernel
def init_ap0_constant():
    for i, j in ap0:
        ap0[i, j] = dx**2 / dt + 4 / Re

@ti.kernel
def init_b0p_constant():
    for i, j in ap0:
        b0p[i, j] = dx**2 / dt + 4 / Re


@ti.kernel
def compute_beta():
    for i, j in beta_v:
        tmp = 0.5 * (v[i, j] + v[i, j + 1])
        beta_v[i, j] = tmp
        

    for i, j in beta_u:
        tmp = 0.5 * (u[i, j] + u[i, j + 1])
        beta_u[i, j] = tmp
        
@ti.kernel
def compute_alpha():
    for i,j in alpha_u:
        tmp = 0.5 * (u[i, j] + u[i + 1, j])
        alpha_u[i, j] = tmp
        
    for i, j in alpha_v:
        tmp = 0.5 * (v[i, j] + v[i + 1, j])
        alpha_v[i, j] = tmp

@ti.kernel
def compute_ap_coefficients():
    for i in range(1, M - 1):
        for j in range(1, M):
            ap0[i, j] = dx**2 / dt + dx * (
                (alpha_u[i, j] - alpha_u[i - 1, j])/2 + 2 / (Re * dx)
                + (alpha_v[i, j] - alpha_v[i, j - 1])/2 + 2 / (Re * dx)
            )
            am0[i, j] = dx * (alpha_u[i - 1, j]/2 + 1 / (Re * dx))
            app0[i, j] = dx * (-alpha_u[i, j]/2 + 1 / (Re * dx))
            apm[i, j] = dx * (alpha_v[i, j - 1]/2 + 1 / (Re * dx))
            app[i, j] = dx * (-alpha_v[i, j]/2 + 1 / (Re * dx))

@ti.kernel
def compute_bp_coefficients():
    for i in range(1, M):
        for j in range(1, M - 1):
            b0p[i, j] = dx**2 / dt + dx * (
                (beta_v[i, j] - beta_v[i, j - 1])/2
                + (beta_u[i, j] - beta_u[i - 1, j])/2
                + 4 / (Re * dx)
            )
            bmp[i, j] = dx * (beta_u[i - 1, j]/2 + 1 / (Re * dx))
            bpp[i, j] = dx * (-beta_u[i, j]/2 + 1 / (Re * dx))
            b0m[i, j] = dx * (beta_v[i, j - 1]/2 + 1 / (Re * dx))
            b0pp[i, j] = dx * (-beta_v[i, j]/2 + 1 / (Re * dx))

@ti.kernel
def update_u_once():
    converged[None] = 1  # Assume convergence
    for i in range(M):
        u_new[i, 0] = 2 * u0 - u_new[i, 1]
        u_new[i, M] = -u_new[i, M - 1]

    for i in range(1, M - 1):
        for j in range(1, M):
            term = (am0[i, j] * u[i - 1, j] + app0[i, j] * u[i + 1, j] +
                    apm[i, j] * u[i, j - 1] + app[i, j] * u[i, j + 1])
            grad_p = dx * (p[i, j - 1] - p[i - 1, j - 1])
            unew_val = (term - grad_p + dx**2 * u_previous[i, j] / dt) / ap0[i, j]

            if ti.abs(unew_val - u[i, j]) > epsilon:
                converged[None] = 0
            u_new[i, j] = unew_val
    
    # Copy to u
    for i, j in u:
        u[i, j] = u_new[i, j]



@ti.kernel
def update_v_once():
    converged[None] = 1  # Assume converged

    for j in range(M):
        v_new[0, j] = -v_new[1, j]
        v_new[M, j] = -v_new[M - 1, j]


    for i in range(1, M):
        for j in range(1, M - 1):
            term = (bmp[i, j] * v[i - 1, j] + bpp[i, j] * v[i + 1, j] +
                        b0m[i, j] * v[i, j - 1] + b0pp[i, j] * v[i, j + 1])
            grad_p = dx * (p[i - 1, j] - p[i - 1, j - 1])
            vnew_val = (term - grad_p + dx ** 2 * v_previous[i, j] / dt) / b0p[i, j]
            if ti.abs(vnew_val - v[i, j]) > epsilon:
                converged[None] = 0
            v_new[i, j] = vnew_val

        # Apply boundary conditions after inner update
    
    for i, j in v:
        v[i, j] = v_new[i, j]



@ti.kernel
def update_p_once():
    converged[None] = 1  # Assume converged at start

    for i in range(1, M):
        for j in range(1, M):
            num = (pp[i + 1, j] / ap0[i, j] + pp[i - 1, j] / ap0[i - 1, j] +
                   pp[i, j + 1] / b0p[i, j] + pp[i, j - 1] / b0p[i, j - 1])
            rhs = (u[i - 1, j] - u[i, j] + v[i, j - 1] - v[i, j]) / dx
            denom = (1 / ap0[i, j] + 1 / ap0[i - 1, j] +
                         1 / b0p[i, j] + 1 / b0p[i, j - 1])
            new_pp = (num + rhs) / denom

            if ti.abs(new_pp - pp[i, j]) > epsilon:
                converged[None] = 0
            pp_new[i, j] = new_pp
    
        # Apply Neumann BCs
    for j in range(M + 1):
        pp_new[0, j] = pp_new[1, j]
        pp_new[M, j] = pp_new[M - 1, j]
    for i in range(M + 1):
        pp_new[i, 0] = pp_new[i, 1]
        pp_new[i, M] = pp_new[i, M - 1]

        # Copy pp_new into pp for next iteration
    for i, j in pp:
        pp[i, j] = pp_new[i, j]

    
@ti.kernel
def correct_uv():
    for i in range(1, M - 1):
        for j in range(1, M):
            u_new[i, j] -= dx * (pp_new[i + 1, j] - pp_new[i, j]) / ap0[i, j]
            #print(u_new[i,j])

    for i in range(1, M):
        for j in range(1, M - 1):
            v_new[i, j] -= dx * (pp_new[i, j + 1] - pp_new[i, j]) / b0p[i, j]

@ti.kernel
def copy_fields():
    for i, j in u:
        u[i, j] = u_new[i, j]
        u_previous[i,j] = u[i,j]
    for i, j in v:
        v[i, j] = v_new[i, j]
        v_previous[i,j] = v[i, j]
    for i,j in p:
        p[i,j] = p_new[i,j]
    for i, j in pp:
        pp[i, j] = pp_new[i, j]

@ti.kernel
def init_fields():
    for i, j in u:
        u_new[i, j] = u[i, j]
        u_previous[i,j] = u[i,j]
    for i, j in v:
        v_new[i, j] = v[i, j]
        v_previous[i,j] = v[i, j]
    for i,j in p:
        p_new[i,j] = p[i,j]

@ti.kernel
def correct_p():
    for i, j in p:
        p_new[i,j] = p[i,j] + pp[i+1,j+1]

def update_u_iterated():
    for _ in range(Max_Inner_Iter):
        update_u_once()
        if converged[None] == 1:
            break

def update_v_iterated():
    for i in range(Max_Inner_Iter):
        update_v_once()
        if converged[None] == 1:
            #print(i)
            break

def update_pressure_iterated():
    for _ in range(Max_Inner_Iter):
        update_p_once()
        if converged[None] == 1:
            break
    correct_p()


import time

import numpy as np
import time
import matplotlib.pyplot as plt
import os
def run():
        # Determine starting point
            # Determine starting point
    
    u.from_numpy(np.load(f"u_field_10000.npy"))
    v.from_numpy(np.load(f"v_field_10000.npy"))
    p.from_numpy(np.load(f"p_field_10000.npy"))
    start_k = 10000 + 1
    
    init_fields()
    init()
    copy_fields()
    last_time = time.time()

    for k in range(start_k,Max_Iteration):
        
        init_ap0_constant()
        init_b0p_constant()
        apply_bc()

        compute_alpha()
        compute_beta()

        compute_ap_coefficients()
        compute_bp_coefficients()

        update_u_iterated()
        update_v_iterated()
        pp.fill(0.0)
        update_pressure_iterated()

        correct_uv()
        copy_fields()

        if k % 100 == 0:
            current_time = time.time()
            elapsed = current_time - last_time
            last_time = current_time

            div = np.max(np.abs(v.to_numpy()[1:, :] - v.to_numpy()[:-1, :]) +
                         np.abs(u.to_numpy()[:, 1:] - u.to_numpy()[:, :-1]))
            print(f"Iteration {k}, divergence: {div:.6f}, time per 100 iterations: {elapsed:.2f} s")

            if div < epsilon:
                break

            # Save velocity field data
            np.save(f"u_field_{k:04d}.npy", u.to_numpy())
            np.save(f"v_field_{k:04d}.npy", v.to_numpy())
            np.save(f"p_field_{k:04d}.npy", p.to_numpy())
            #np.save(f"v_field_{k:04d}.npy", v.to_numpy())

            v_numpy = v.to_numpy()
            mid_x = v_numpy.shape[1] // 2  # Middle x index (column)
            max_v_mid_x = np.max(v_numpy[:, mid_x])
            min_v_mid_x = np.min(v_numpy[:, mid_x])
            

            print(f"Max |v| on mid x-line at iteration {k}: {max_v_mid_x:.6f}")
            print(f"Min |v| on mid x-line at iteration {k}: {min_v_mid_x:.6f}")


            
            # Plot streamlines
            U = (u.to_numpy()[:, :-1] + u.to_numpy()[:, 1:]) / 2
            V = (v.to_numpy()[:-1, :] + v.to_numpy()[1:, :]) / 2
            x = np.linspace(0, L, M)
            X, Y = np.meshgrid(x, x)
            plt.figure(figsize=(8, 6))
            plt.streamplot(X, Y, U.T, V.T)
            plt.title("2D Velocity Streamlines (Taichi)")
            plt.xlabel("X")
            plt.ylabel("Y")
            plt.axis("equal")
            plt.savefig(f"test_taichi_{k:04d}.png")
            plt.close()

run()
