"""Debug ballistic integration details"""
import numpy as np
import sys; sys.path.insert(0, 'scripts')
from ballistic_comparison import integrate_trajectory, K_DRAG

pitch = 0.01
v0 = 22
vx0 = v0 * np.cos(pitch)
vy0 = v0 * np.sin(pitch)
print(f'K_DRAG={K_DRAG:.6f}')
print(f'vx0={vx0:.4f}, vy0={vy0:.4f}')

xs, ys, ts = integrate_trajectory(pitch, v0)
print(f'Drag model: {len(xs)} points')
for i in range(min(len(xs), 20)):
    print(f'  [{i}] t={ts[i]:.4f}, x={xs[i]:.4f}, y={ys[i]:.6f}')
if len(xs) > 20:
    print(f'  ... last t={ts[-1]:.4f}, last y={ys[-1]:.6f}')

# Plain RK4 no drag
G = 9.7833
xs2, ys2, ts2 = [], [], []
state = np.array([0.0, 0.0, vx0, vy0])
t = 0.0; dt = 0.005
def deriv2(s): return np.array([s[2], s[3], 0.0, -G])
while state[1] >= 0 and t < 3.0:
    xs2.append(state[0]); ys2.append(state[1]); ts2.append(t)
    k1 = deriv2(state); k2 = deriv2(state + 0.5*dt*k1)
    k3 = deriv2(state + 0.5*dt*k2); k4 = deriv2(state + dt*k3)
    state += (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4); t += dt
print(f'\nNo drag: {len(xs2)} points')
for i in range(min(len(xs2), 20)):
    print(f'  [{i}] t={ts2[i]:.4f}, x={xs2[i]:.4f}, y={ys2[i]:.6f}')
if len(xs2) > 20:
    print(f'  ... last t={ts2[-1]:.4f}, last y={ys2[-1]:.6f}')
