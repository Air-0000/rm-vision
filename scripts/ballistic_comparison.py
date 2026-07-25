#!/usr/bin/env python3
"""
Ballistic Model Comparison: Gravity-Only vs Air Drag
=====================================================
Compare the current simplified gravity-only trajectory model with
an improved model that includes quadratic air drag (Cd * v^2).

Current model (tools/trajectory.cpp):
  - Gravity only: g = 9.7833 m/s^2
  - Closed-form solution for pitch angle
  - Picks the lower (faster) trajectory

Improved model:
  - Gravity + quadratic air drag
  - Numerical integration (RK4) with drag
  - Iterative pitch solver

RoboMaster 17mm projectile parameters:
  - Mass: ~3.2g (0.0032 kg)
  - Diameter: 17mm (0.017m)
  - Muzzle velocity: ~22 m/s (configurable)
  - Drag coefficient (sphere): Cd ≈ 0.47
  - Air density: ρ ≈ 1.2 kg/m^3

Results show: at what distance does air drag become significant
(>0.1 rad pitch difference, >10% fly time increase)?
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
#  Parameters
# ============================================================
G = 9.7833           # Gravity (Shanghai), m/s^2
V0 = 22.0            # Muzzle velocity, m/s
MASS = 0.0032        # Projectile mass, kg
DIAMETER = 0.017     # Projectile diameter, m
RADIUS = DIAMETER / 2
AREA = np.pi * RADIUS**2  # Cross-section, m^2
CD = 0.47            # Drag coefficient (sphere)
RHO = 1.2            # Air density, kg/m^3

# Drag coefficient: k = 0.5 * rho * Cd * A / m
K_DRAG = 0.5 * RHO * CD * AREA / MASS


# ============================================================
#  Model 1: Gravity-Only (current, closed-form)
# ============================================================

def solve_gravity_only(d, h, v0=V0):
    """
    Current gravity-only model from tools/trajectory.cpp.
    
    Returns: (pitch_rad, fly_time_s, solvable)
    
    Formula:
      a = g*d^2 / (2*v0^2)
      b = -d
      c = a + h
      delta = b^2 - 4*a*c
      
      Two solutions (lob and high), pick lower (faster) trajectory.
    """
    a = G * d * d / (2 * v0 * v0)
    b = -d
    c = a + h
    delta = b * b - 4 * a * c
    
    if delta < 0:
        return 0, 0, False
    
    tan1 = (-b + np.sqrt(delta)) / (2 * a)
    tan2 = (-b - np.sqrt(delta)) / (2 * a)
    pitch1 = np.arctan(tan1)
    pitch2 = np.arctan(tan2)
    t1 = d / (v0 * np.cos(pitch1))
    t2 = d / (v0 * np.cos(pitch2))
    
    if t1 < t2:
        return pitch1, t1, True
    else:
        return pitch2, t2, True


# ============================================================
#  Model 2: Gravity + Air Drag (RK4 numerical integration)
# ============================================================

def drag_accel(vx, vy):
    """
    Compute drag deceleration in x and y directions.
    
    Drag force: F_drag = -0.5 * rho * Cd * A * v^2 * (unit velocity vector)
    Drag accel: a_drag = F_drag / m = -k * v^2 * (unit vector)
    
    Components:
      ax_drag = -k * v * vx  (v * vx = v^2 * cos(theta))
      ay_drag = -k * v * vy  (v * vy = v^2 * sin(theta))
    """
    v = np.sqrt(vx**2 + vy**2)
    if v < 1e-10:
        return 0, 0
    ax = -K_DRAG * v * vx
    ay = -K_DRAG * v * vy
    return ax, ay


def integrate_trajectory(pitch, v0=V0, dt=0.005, max_t=3.0):
    """
    RK4 integration of 2D projectile motion with drag.
    Faster version: dt=0.005, max_t=3.0.
    """
    vx0 = v0 * np.cos(pitch)
    vy0 = v0 * np.sin(pitch)
    
    def deriv(state):
        x, y, vx, vy = state
        v = np.sqrt(vx*vx + vy*vy)
        ax = -K_DRAG * v * vx
        ay = -G - K_DRAG * v * vy
        return np.array([vx, vy, ax, ay])
    
    state = np.array([0.0, 0.0, vx0, vy0])
    t = 0.0
    xs, ys, ts = [], [], []
    
    while state[1] >= 0 and t < max_t:
        xs.append(state[0]); ys.append(state[1]); ts.append(t)
        k1 = deriv(state)
        k2 = deriv(state + 0.5*dt*k1)
        k3 = deriv(state + 0.5*dt*k2)
        k4 = deriv(state + dt*k3)
        state += (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        t += dt
    
    # Append the ground-crossing point (y < 0) for proper hit detection
    if t < max_t:
        xs.append(state[0]); ys.append(state[1]); ts.append(t)
    
    return np.array(xs), np.array(ys), np.array(ts)


def solve_with_drag(d_target, h_target, v0=V0, max_iter=15):
    """Bisection-based pitch solver with drag compensation."""
    p_g, _, solvable = solve_gravity_only(d_target, h_target, v0)
    if not solvable:
        return 0, 0, False
    
    # Use gravity-only pitch as lower bound; go up to 30 deg as upper
    pitch_lo = max(0.0, p_g * 0.8)
    pitch_hi = min(np.pi/6, p_g * 3.0 + 0.1)  # up to 30 deg
    
    best_pitch = p_g
    best_error = 1e10
    best_ground_idx = -1
    saved_xs, saved_ts = None, None
    
    for _ in range(max_iter):
        pitch = (pitch_lo + pitch_hi) / 2
        xs, ys, ts = integrate_trajectory(pitch, v0)
        
        if len(xs) < 5:
            pitch_hi = pitch
            continue
        
        # Find ground impact: first point with y < 0
        ground_idx = -1
        for i in range(len(ys)):
            if ys[i] < 0:
                ground_idx = i
                break
        
        if ground_idx < 0:
            # Didn't hit ground within max_t (pitch too high)
            pitch_hi = pitch
            continue
        
        actual_d = xs[ground_idx]
        error = actual_d - d_target
        
        if abs(error) < best_error:
            best_error = abs(error)
            best_pitch = pitch
            best_ground_idx = ground_idx
            saved_xs, saved_ts = xs, ts
        
        if abs(error) < 0.005:  # 5mm accuracy
            return pitch, ts[ground_idx], True
        
        if error > 0:
            pitch_hi = pitch  # Overshot, reduce pitch
        else:
            pitch_lo = pitch  # Undershot, increase pitch
    
    # Fallback: best found
    if best_ground_idx >= 0 and saved_ts is not None:
        return best_pitch, saved_ts[best_ground_idx], True
    return best_pitch, 0, False


# ============================================================
#  Comparison
# ============================================================

def compare_models(distances, h_target=0.0):
    """
    Compare gravity-only vs drag model across a range of distances.
    
    Returns: dict with arrays of pitch, fly_time, and errors
    """
    results = {'d': [], 'pitch_grav': [], 'pitch_drag': [], 
               't_grav': [], 't_drag': [], 'pitch_diff': [], 't_diff_pct': []}
    
    for d in distances:
        p_g, t_g, ok_g = solve_gravity_only(d, h_target)
        if not ok_g:
            continue
        
        p_d, t_d, ok_d = solve_with_drag(d, h_target)
        if not ok_d:
            continue
        
        results['d'].append(d)
        results['pitch_grav'].append(p_g)
        results['pitch_drag'].append(p_d)
        results['t_grav'].append(t_g)
        results['t_drag'].append(t_d)
        results['pitch_diff'].append(abs(p_d - p_g))
        results['t_diff_pct'].append((t_d - t_g) / t_g * 100)
    
    return results


def plot_trajectories():
    """Plot trajectory curves for both models at selected distances."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Ballistic Model Comparison: Gravity-Only vs Air Drag\n'
                 f'(V0={V0}m/s, Mass={MASS*1000:.1f}g, Cd={CD}, Dia={DIAMETER*1000:.0f}mm)')
    
    test_distances = [2, 5, 8, 12]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(test_distances)))
    
    ax_traj = axes[0, 0]
    ax_zoom = axes[0, 1]
    
    for i, d in enumerate(test_distances):
        p_g, _, _ = solve_gravity_only(d, 0)
        p_d, _, _ = solve_with_drag(d, 0)
        
        xs_g, ys_g, _ = integrate_trajectory(p_g)
        xs_d, ys_d, _ = integrate_trajectory(p_d)
        
        ax_traj.plot(xs_g, ys_g, '--', color=colors[i], lw=1.5, 
                    label=f'{d}m grav')
        ax_traj.plot(xs_d, ys_d, '-', color=colors[i], lw=2,
                    label=f'{d}m drag')
        
        # Zoom at landing zone
        ax_zoom.plot(xs_g, ys_g, '--', color=colors[i], lw=1.5)
        ax_zoom.plot(xs_d, ys_d, '-', color=colors[i], lw=2)
    
    ax_traj.set_xlabel('Distance (m)'); ax_traj.set_ylabel('Height (m)')
    ax_traj.set_title('Full Trajectory'); ax_traj.legend(fontsize=8); ax_traj.grid(alpha=0.3)
    ax_traj.set_ylim(0, None)
    
    ax_zoom.set_xlim(0, 13); ax_zoom.set_ylim(-0.2, 0.5)
    ax_zoom.set_xlabel('Distance (m)'); ax_zoom.set_ylabel('Height (m)')
    ax_zoom.set_title('Zoom: Landing Zone'); ax_zoom.grid(alpha=0.3)
    
    # Pitch angle vs distance
    ax = axes[1, 0]
    distances = np.arange(0.5, 15.0, 0.2)
    r = compare_models(distances, 0)
    ax.plot(r['d'], np.degrees(r['pitch_grav']), 'b--', lw=2, label='Gravity only')
    ax.plot(r['d'], np.degrees(r['pitch_drag']), 'r-', lw=2, label='With drag')
    ax.set_xlabel('Distance (m)'); ax.set_ylabel('Pitch (deg)')
    ax.set_title('Required Pitch vs Distance'); ax.legend(); ax.grid(alpha=0.3)
    
    # Fly time and error
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax.plot(r['d'], r['t_grav'], 'b--', lw=2, label='Fly time (grav)')
    ax.plot(r['d'], r['t_drag'], 'r-', lw=2, label='Fly time (drag)')
    ax2.plot(r['d'], r['pitch_diff'], 'g-', lw=2, label='Pitch error (drag-grav)')
    
    # Mark significance threshold
    pitch_diffs = np.array(r['pitch_diff'])
    if len(pitch_diffs) > 0 and np.any(pitch_diffs > 0.1):
        sig_idx = np.argmax(pitch_diffs > 0.1)
        sig_d = r['d'][sig_idx]
        ax2.axvline(sig_d, color='gray', ls=':', alpha=0.6)
        ax2.text(sig_d+0.2, 0.15, f'Significant at\n{sig_d:.1f}m', fontsize=9, color='gray')
    
    ax.set_xlabel('Distance (m)'); ax.set_ylabel('Fly time (s)')
    ax2.set_ylabel('Pitch diff (rad)', color='g')
    ax.set_title('Fly Time & Pitch Error vs Distance')
    
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ballistic_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    return 'ballistic_comparison.png'


def print_results():
    """Print tabular comparison at standard distances."""
    distances = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]
    r = compare_models(distances, 0)
    
    print(f"Ballistic Model Comparison: Gravity-Only vs Air Drag")
    print(f"Parameters: V0={V0}m/s, Mass={MASS*1000:.1f}g, Cd={CD}, k={K_DRAG:.4f}")
    print(f"{'Dist(m)':<10} {'Pitch_grav(deg)':<18} {'Pitch_drag(deg)':<18} {'Diff(deg)':<12} {'t_grav(s)':<12} {'t_drag(s)':<12} {'t_diff(%)':<12}")
    print("-" * 94)
    
    for i in range(len(r['d'])):
        print(f"{r['d'][i]:<10.1f} "
              f"{np.degrees(r['pitch_grav'][i]):<18.4f} "
              f"{np.degrees(r['pitch_drag'][i]):<18.4f} "
              f"{np.degrees(r['pitch_diff'][i]):<12.4f} "
              f"{r['t_grav'][i]:<12.4f} "
              f"{r['t_drag'][i]:<12.4f} "
              f"{r['t_diff_pct'][i]:<12.2f}")


def main():
    print_results()
    fname = plot_trajectories()
    print(f"\nPlot saved: {fname}")


if __name__ == '__main__':
    main()
