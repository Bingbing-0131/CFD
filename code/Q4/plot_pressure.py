import numpy as np
import matplotlib.pyplot as plt

# 加载数据
data = np.load('flow_simulation_results_100.npz')
u = data['u']
v = data['v']
x = data['x']
y = data['y']
L = x[-1]

# 网格步长和Reynolds数
dx = 20 / 128
dy = 1 / 128
Re = 500

# 初始化压力场
p = np.zeros((128+1, 128+1))  # 注意 shape 应为 (Mx+1, My+1)

# 找到接近 x=3/4*L 的索引
x_target = 0.99 * L
i = np.argmin(np.abs(x - x_target))

def solve_pressure_poisson(p, u, v, dx, dy, Re, max_iter=1, tol=1e-5):
    p_new = p.copy()
    for it in range(max_iter):
        p_old = p_new.copy()

        rhs = np.zeros_like(p)
        for i in range(1, p.shape[0]-1):
            for j in range(1, p.shape[1]-1):
                dudx = (u[i+1,j] - u[i-1,j]) / (2*dx)
                dvdy = (v[i,j+1] - v[i,j-1]) / (2*dy)
                du_dx2 = (u[i+1,j] -2*u[i,j]+ u[i-1,j]) / (2*dx)
                dv_dy2 = (v[i,j+1] -2*v[i,j]+ v[i,j-1]) / (2*dy)
                dudv = ((u[i,j+1] - u[i,j-1]) / (2*dy)) * ((v[i+1,j] - v[i-1,j]) / (2*dx))
                p[i,j] = -(du_dx2 + 2*dudv + dv_dy2)
                if abs(p[i,j])<1e-4:
                    p[i,j]=0


    return p

# 计算压力场
p = solve_pressure_poisson(p, u, v, dx, dy, Re)

# 创建坐标网格
X, Y = np.meshgrid(x, y)

# 绘制二维压力等值图
plt.figure(figsize=(10, 5))
cp = plt.contourf(X, Y, p.T, levels=50, cmap='jet')  # 注意转置 p.T 使其匹配 X-Y 网格
plt.colorbar(cp, label='Pressure')
plt.title('2D Pressure Distribution')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.savefig("pressure_2D_100.png")
plt.show()

