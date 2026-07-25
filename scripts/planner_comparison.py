#!/usr/bin/env python3
"""
Trajectory Planner Comparison: MPC-QP vs Quintic Polynomial
============================================================
Compare two trajectory planning approaches for spinning target tracking.

Scenario: a 4-armor vehicle spinning at omega rad/s at distance DIST,
armor plates switch every 90 degrees, causing yaw jumps in the shooting trajectory.

Method 1 (MPC-QP):  QP-based MPC via OSQP (simulating TinyMPC)
Method 2 (Quintic): Explicit quintic polynomial transition smoothing

Metrics: tracking error, acc constraint violation, fire window %, compute time
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import osqp
from scipy import sparse

# ============================================================
#  Parameters
# ============================================================
DT = 0.01
HORIZON = 100
HALF_HORIZON = 50
MAX_YAW_ACC = 50.0
FIRE_THRESH = 0.0035
BULLET_SPEED = 22.0
DIST = 3.0
OMEGA = 14.0
ARMOR_NUM = 4
RADIUS = 0.2


def limit_rad(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ============================================================
#  Generate shooting trajectory (with armor-switch yaw jumps)
# ============================================================
def gen_shooting_traj(omega=OMEGA, dist=DIST):
    """
    Simulate a 4-armor vehicle spinning at omega rad/s at distance dist.
    At each time step, select the armor plate closest to the gimbal (origin).
    When the nearest armor switches, the target yaw jumps ~2*atan(RADIUS/dist) rad.
    
    Returns: traj [HORIZON, 2] — (yaw, yaw_vel)
    """
    traj = np.zeros((HORIZON, 2))
    t_fly = dist / BULLET_SPEED
    
    for i in range(HORIZON):
        t = (i - HALF_HORIZON) * DT
        angle = omega * (t + t_fly)
        best_yaw = np.inf
        for aid in range(ARMOR_NUM):
            a_angle = angle + aid * 2*np.pi/ARMOR_NUM
            ax = -RADIUS * np.cos(a_angle)
            ay = -dist - RADIUS * np.sin(a_angle)
            yaw = np.arctan2(ay, ax)
            if abs(yaw) < abs(best_yaw):
                best_yaw = yaw
        traj[i, 0] = best_yaw
    
    # Finite-difference velocity
    for i in range(1, HORIZON):
        traj[i, 1] = limit_rad(traj[i,0] - traj[i-1,0]) / DT
    traj[0, 1] = traj[1, 1]
    
    return traj


# ============================================================
#  Method 1: MPC-QP (via OSQP)
# ============================================================
def solve_mpc(x_ref, x0):
    """Double integrator MPC solved as QP via OSQP."""
    n, m = 2, 1
    N = HORIZON
    A = np.array([[1., DT], [0., 1.]])
    B = np.array([[0.], [DT]])
    
    # Variables: z = [x0; x1; ...; x_{N-1}; u0; ...; u_{N-2}]
    nz = N * n + (N-1) * m
    
    # Cost: 0.5*z^T*P*z + q^T*z
    # J = sum_k (x_k - x_ref_k)^T * Q * (x_k - x_ref_k) + u_k^T * R * u_k
    # P = 2*Q for states, 2*R for controls
    P = sparse.csc_matrix((nz, nz))
    for k in range(N):
        P = P + sparse.csc_matrix(([2*9e6, 2*0.0], ([k*n, k*n+1], [k*n, k*n+1])), shape=(nz, nz))
    for k in range(N-1):
        idx = N*n + k
        P = P + sparse.csc_matrix(([2*1.0], ([idx], [idx])), shape=(nz, nz))
    
    q = np.zeros(nz)
    for k in range(N):
        q[k*n] = -2.0 * 9e6 * x_ref[k, 0]
    
    # Equality: dynamics + initial state
    n_eq = (N-1)*n + n
    A_eq = sparse.lil_matrix((n_eq, nz))
    b_eq = np.zeros(n_eq)
    
    for k in range(N-1):
        row = k * n
        cxk = k * n
        cxk1 = (k+1) * n
        cuk = N*n + k*m
        A_eq[row:row+n, cxk:cxk+n] = A
        A_eq[row:row+n, cxk1:cxk1+n] = -np.eye(n)
        A_eq[row:row+n, cuk:cuk+m] = B
    
    # Initial condition: x0
    row = (N-1)*n
    A_eq[row:row+n, 0:n] = np.eye(n)
    b_eq[row:row+n] = x0
    
    # Inequality: |u| <= max_acc
    n_ineq = 2 * (N-1)
    A_ineq = sparse.lil_matrix((n_ineq, nz))
    l_ineq = np.full(n_ineq, -np.inf)
    u_ineq = np.full(n_ineq, MAX_YAW_ACC)
    for k in range(N-1):
        col = N*n + k
        A_ineq[2*k, col] = 1.0
        A_ineq[2*k+1, col] = -1.0
        l_ineq[2*k+1] = -MAX_YAW_ACC
    
    A_total = sparse.csc_matrix(sparse.vstack([A_eq, A_ineq.tocsc()]))
    l_total = np.hstack([b_eq, l_ineq])
    u_total = np.hstack([b_eq, u_ineq])
    
    t0 = time.perf_counter()
    prob = osqp.OSQP()
    prob.setup(P, q, A_total, l_total, u_total, verbose=False, eps_abs=1e-3, eps_rel=1e-3)
    res = prob.solve()
    dt_us = (time.perf_counter() - t0) * 1e6
    
    if res.info.status != 'solved':
        return x_ref, np.zeros((N-1, 1)), dt_us
    
    x_opt = res.x[:N*n].reshape(N, n)
    u_opt = res.x[N*n:].reshape(N-1, m)
    return x_opt, u_opt, dt_us


# ============================================================
#  Method 2: Explicit Quintic Polynomial Planner
# ============================================================

def quintic_coeffs(p0, v0, a0, p1, v1, a1, T):
    """Solve for quintic polynomial coefficients [a0..a5]."""
    M = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0],
        [1, T, T**2, T**3, T**4, T**5],
        [0, 1, 2*T, 3*T**2, 4*T**3, 5*T**4],
        [0, 0, 2, 6*T, 12*T**2, 20*T**3],
    ])
    b = np.array([p0, v0, a0, p1, v1, a1])
    return np.linalg.solve(M, b)


def quintic_eval(coeffs, t):
    """Evaluate quintic at t: returns (pos, vel, acc)."""
    a0, a1, a2, a3, a4, a5 = coeffs
    pos = a0 + a1*t + a2*t**2 + a3*t**3 + a4*t**4 + a5*t**5
    vel = a1 + 2*a2*t + 3*a3*t**2 + 4*a4*t**3 + 5*a4*t**4
    acc = 2*a2 + 6*a3*t + 12*a4*t**2 + 20*a5*t**3
    return pos, vel, acc


def solve_quintic(x_ref):
    """
    Explicit quintic polynomial trajectory planner.
    
    Strategy:
      - "Follow segments": match shooting trajectory exactly (zero error)
      - "Transition segments": smooth C2-continuous quintic polynomials
        that connect two follow segments across an armor-switch jump.
      - Automatically increase transition time if acceleration exceeds limits.
    """
    N = HORIZON
    x_opt = x_ref.copy()
    
    # Detect jump points: |delta yaw| > 0.08 rad / step
    jumps = []
    for i in range(1, N):
        if abs(limit_rad(x_ref[i,0] - x_ref[i-1,0])) > 0.08:
            jumps.append(i)
    
    if not jumps:
        return x_opt, np.zeros((N-1, 1))
    
    # Group consecutive jumps
    groups = []
    g = [jumps[0]]
    for j in jumps[1:]:
        if j - g[-1] <= 3:
            g.append(j)
        else:
            groups.append(g)
            g = [j]
    groups.append(g)
    
    for g in groups:
        sw_start = g[0]
        sw_end = g[-1]
        
        # Boundary states before/after the jump group
        i0 = max(0, sw_start - 3)
        i1 = min(N-1, sw_end + 3)
        
        p0, v0 = x_ref[i0, 0], x_ref[i0, 1]
        a0 = (x_ref[min(N-1,i0+1),1] - x_ref[max(0,i0-1),1]) / (2*DT) if 0 < i0 < N-1 else 0.0
        p1, v1 = x_ref[i1, 0], x_ref[i1, 1]
        a1 = (x_ref[min(N-1,i1+1),1] - x_ref[max(0,i1-1),1]) / (2*DT) if 0 < i1 < N-1 else 0.0
        
        # Fix angle wrapping for large jumps
        if p1 - p0 > np.pi: p1 -= 2*np.pi
        elif p1 - p0 < -np.pi: p1 += 2*np.pi
        
        # Find minimum transition time that satisfies acc limit
        T_trans = max(0.05, (sw_end - sw_start) * DT * 0.5)
        for _ in range(10):
            coeffs = quintic_coeffs(p0, v0, a0, p1, v1, a1, T_trans)
            max_a = 0.0
            for t in np.linspace(0, T_trans, 20):
                _, _, acc = quintic_eval(coeffs, t)
                max_a = max(max_a, abs(acc))
            if max_a <= MAX_YAW_ACC or T_trans > 0.5:
                break
            T_trans *= 1.5
        
        # Generate transition trajectory
        coeffs = quintic_coeffs(p0, v0, a0, p1, v1, a1, T_trans)
        for j, idx in enumerate(range(sw_start, min(sw_end + 5, N))):
            t = min(j * DT, T_trans)
            pos, vel, _ = quintic_eval(coeffs, t)
            x_opt[idx, 0] = pos
            x_opt[idx, 1] = vel
    
    # Compute acceleration profile
    u = np.zeros((N-1, 1))
    for i in range(N-1):
        u[i,0] = limit_rad(x_opt[i+1,0] - x_opt[i,0]) / DT - x_opt[i,1]
    
    return x_opt, u


# ============================================================
#  Metrics
# ============================================================

def metrics(x_planned, u, x_ref):
    err = np.abs(limit_rad(x_planned[:,0] - x_ref[:,0]))
    return {
        'mean_err': float(np.mean(err)),
        'max_err': float(np.max(err)),
        'acc_violation': float(np.mean(np.abs(u[:,0]) > MAX_YAW_ACC) * 100) if len(u) > 0 else 0,
        'max_acc': float(np.max(np.abs(u[:,0]))) if len(u) > 0 else 0,
        'fire_pct': float(np.mean(err < FIRE_THRESH) * 100),
    }


# ============================================================
#  Main
# ============================================================

def run(omega):
    x_ref = gen_shooting_traj(omega=omega)
    x0 = np.array([x_ref[0,0], x_ref[0,1]])
    
    t0 = time.perf_counter()
    x_mpc, u_mpc, dt_mpc = solve_mpc(x_ref, x0)
    t_mpc = (time.perf_counter() - t0) * 1e6 + dt_mpc
    
    t0 = time.perf_counter()
    x_qui, u_qui = solve_quintic(x_ref)
    t_qui = (time.perf_counter() - t0) * 1e6
    
    m0 = metrics(x_ref, np.zeros((HORIZON-1,1)), x_ref)
    m1 = metrics(x_mpc, u_mpc, x_ref)
    m2 = metrics(x_qui, u_qui, x_ref)
    
    return x_ref, x_mpc, x_qui, u_mpc, u_qui, m0, m1, m2, t_mpc, t_qui


def print_header():
    print("=" * 110)
    print(f"  {'Metric':<25} {'Raw Ref':<18} {'MPC-QP':<18} {'Quintic':<18} {'Quintic vs MPC':<18}")
    print("=" * 110)


def print_row(name, v0, v1, v2, ratio=""):
    print(f"  {name:<25} {v0:<18} {v1:<18} {v2:<18} {ratio:<18}")


def print_metrics(m0, m1, m2, t1, t2):
    print_row("Mean tracking error (rad)", f"{m0['mean_err']:.6f}", f"{m1['mean_err']:.6f}", f"{m2['mean_err']:.6f}")
    print_row("Max tracking error (rad)", f"{m0['max_err']:.6f}", f"{m1['max_err']:.6f}", f"{m2['max_err']:.6f}")
    print_row("Acc violation (%)", f"{m0['acc_violation']:.1f}", f"{m1['acc_violation']:.1f}", f"{m2['acc_violation']:.1f}")
    print_row("Max acc (rad/s^2)", f"{m0['max_acc']:.1f}", f"{m1['max_acc']:.1f}", f"{m2['max_acc']:.1f}")
    print_row("Fire window (%)", f"{m0['fire_pct']:.1f}", f"{m1['fire_pct']:.1f}", f"{m2['fire_pct']:.1f}")
    print_row("Solve time (us)", "N/A", f"{t1:.1f}", f"{t2:.1f}", f"{t2/max(t1,1):.1f}x")


def plot(x_ref, x_mpc, x_qui, u_mpc, u_qui, omega):
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(f'Planner Comparison (Omega={omega} rad/s, Dist={DIST}m, MaxAcc={MAX_YAW_ACC})')
    t_ms = np.arange(HORIZON) * DT * 1000
    
    # Row 1: Yaw trajectory
    ax = axes[0,0]
    ax.plot(t_ms, x_ref[:,0], 'k--', label='Shooting traj (raw)', alpha=0.4)
    ax.plot(t_ms, x_mpc[:,0], 'b-', label='MPC-QP', lw=2)
    ax.plot(t_ms, x_qui[:,0], 'r-', label='Quintic poly', lw=2)
    ax.set_ylabel('Yaw (rad)'); ax.set_title('Yaw Trajectory'); ax.legend(); ax.grid(alpha=0.3)
    
    # Row 1 right: Tracking error
    ax = axes[0,1]
    ax.plot(t_ms, np.abs(limit_rad(x_mpc[:,0] - x_ref[:,0])), 'b-', lw=2, label='MPC-QP')
    ax.plot(t_ms, np.abs(limit_rad(x_qui[:,0] - x_ref[:,0])), 'r-', lw=2, label='Quintic')
    ax.axhline(FIRE_THRESH, color='gray', ls=':', label=f'Fire thresh={FIRE_THRESH}')
    ax.set_ylabel('|Error| (rad)'); ax.set_title('Deviation from Reference'); ax.legend(); ax.grid(alpha=0.3)
    
    # Row 2: Velocity
    ax = axes[1,0]
    ax.plot(t_ms, x_ref[:,1], 'k--', alpha=0.4)
    ax.plot(t_ms, x_mpc[:,1], 'b-', lw=2)
    ax.plot(t_ms, x_qui[:,1], 'r-', lw=2)
    ax.set_ylabel('Yaw vel (rad/s)'); ax.set_title('Yaw Velocity'); ax.grid(alpha=0.3)
    
    # Row 2 right: Acceleration
    ax = axes[1,1]
    u_mpc_plot = np.zeros(HORIZON); u_mpc_plot[:-1] = u_mpc[:,0]
    u_qui_plot = np.zeros(HORIZON); u_qui_plot[:-1] = u_qui[:,0]
    ax.plot(t_ms, u_mpc_plot, 'b-', lw=2, label='MPC-QP')
    ax.plot(t_ms, u_qui_plot, 'r-', lw=2, label='Quintic')
    ax.axhline(MAX_YAW_ACC, color='gray', ls=':', label=f'max={MAX_YAW_ACC}')
    ax.axhline(-MAX_YAW_ACC, color='gray', ls=':', alpha=0.5)
    ax.set_ylabel('Accel (rad/s^2)'); ax.set_title('Yaw Acceleration'); ax.legend(); ax.grid(alpha=0.3)
    
    # Row 3: Fire signal
    ax = axes[2,0]
    fire_mpc = np.abs(limit_rad(x_mpc[:,0] - x_ref[:,0])) < FIRE_THRESH
    fire_qui = np.abs(limit_rad(x_qui[:,0] - x_ref[:,0])) < FIRE_THRESH
    ax.plot(t_ms, np.zeros(HORIZON), 'k--', alpha=0.3, label='Raw ref')
    ax.plot(t_ms, fire_mpc.astype(int), 'b-', lw=2, drawstyle='steps-post', label='MPC-QP')
    ax.plot(t_ms, fire_qui.astype(int), 'r-', lw=2, drawstyle='steps-post', label='Quintic')
    ax.set_ylabel('Fire'); ax.set_title(f'Fire Signal (thresh={FIRE_THRESH} rad)')
    ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(-0.1, 1.2)
    
    # Row 3 right: Bar chart
    ax = axes[2,1]
    names = ['Raw traj', 'MPC-QP', 'Quintic']
    vals = [
        np.mean(np.abs(limit_rad(x_ref[:,0] - x_ref[:,0])) < FIRE_THRESH) * 100,
        np.mean(fire_mpc) * 100,
        np.mean(fire_qui) * 100,
    ]
    colors = ['gray', 'blue', 'red']
    bars = ax.bar(names, vals, color=colors, alpha=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=11)
    ax.set_ylabel('Fire window (%)'); ax.set_title('Fire Window'); ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    fname = f'planner_comparison_w{omega}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    return fname


def main():
    print(f"Trajectory Planner Comparison: MPC-QP vs Quintic Polynomial")
    print(f"{'Param':<20} {'Value':<10}")
    print("-" * 30)
    print(f"{'Omega (rad/s)':<20} {OMEGA:<10}")
    print(f"{'Distance (m)':<20} {DIST:<10}")
    print(f"{'Max acc (rad/s^2)':<20} {MAX_YAW_ACC:<10}")
    print(f"{'Fire threshold (rad)':<20} {FIRE_THRESH:<10}")
    print()
    
    x_ref, x_mpc, x_qui, u_mpc, u_qui, m0, m1, m2, t1, t2 = run(OMEGA)
    print_header()
    print_metrics(m0, m1, m2, t1, t2)
    print()
    
    # Sweep over spin rates
    print("=" * 110)
    print("  Fire window at different spin rates")
    print("=" * 110)
    omegas = [2, 5, 8, 11, 14, 17, 20]
    print(f"\n{'Omega (rad/s)':<16} {'Raw ref(%)':<15} {'MPC-QP(%)':<15} {'Quintic(%)':<15} {'MPC(us)':<12} {'Quintic(us)':<12}")
    print("-" * 85)
    for w in omegas:
        _, _, _, _, _, m0, m1, m2, t1, t2 = run(w)
        print(f"{w:<16} {m0['fire_pct']:<15.1f} {m1['fire_pct']:<15.1f} {m2['fire_pct']:<15.1f} {t1:<12.1f} {t2:<12.1f}")
    
    fname = plot(x_ref, x_mpc, x_qui, u_mpc, u_qui, OMEGA)
    print(f"\nPlot saved: {fname}")


if __name__ == '__main__':
    main()
