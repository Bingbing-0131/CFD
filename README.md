# Computational Fluid Dynamics

---

# Q1 Principle of Generating Body-Fitted Grids Using Elliptic Equations

Laplacian smoothing with orthogonality and spacing control is used to generate high-quality body-fitted meshes with Taichi acceleration

<p align="center">
  <img src="img/jacobi_grid_intersect_modify.png" width="60%">
</p>

<p align="center"><em>Grid generation for NACA0012</em></p>

---

# Q2 Lid-Driven Cavity Flow

We use the SIMPLE algorithm to solve the two-dimensional incompressible Navier–Stokes equations in a square cavity of size \(L = 1\), where the top lid moves with a uniform velocity \(U\).

Also a Taichi implementation of a multigrid solver from the Physics Simulation class.

<p align="center">
  <img src="img/p_loaded_streamlines_400_mid.png" width="100%">
</p>

<p align="center"><em>Re = 400 with midpoint scheme, streamlines visualization</em></p>

---

# Q3 Plane Poiseuille Flow

<p align="center">
  <img src="img/100_u.png" width="60%">
</p>

<p align="center"><em>Re = 100, velocity profile at \(3/4\,L\)</em></p>
