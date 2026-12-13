#sweep.py  Fast trot sweep
# Runs trot.py's open loop gait over a grid of speed/period/step height, prints who stays up, steady speed after the ramp and peak knee torque. usage: python sim/sweep.py
import sys
import numpy as np
import mujoco
sys.argv = sys.argv[:1]          # trot.py reads its own argv at import, keep it on defaults
import mac
import trot

T_END, T_STEADY = 8.0, 3.0       # s. speed gets measured from T_STEADY on, well after the 1 s ramp
GRID = [(v, t, 0.08) for v in (2.5, 2.78, 3.0, 4.17) for t in (0.2, 0.25)]


def one(v, t, hgt):
    trot.V, trot.T, trot.H = v, t, hgt
    m, d = mac.load()
    knee = [m.actuator(f"{n}_knee").id for n, _, _ in mac.LEGS]
    peak_knee, x_s = 0.0, None
    while d.time < T_END:
        mac.drive(m, d, trot.ctrl_at(m, d.time))
        mujoco.mj_step(m, d)
        peak_knee = max(peak_knee, float(np.abs(d.actuator_force[knee]).max()))
        if x_s is None and d.time >= T_STEADY:
            x_s = d.qpos[0]
        w, x, y, _ = d.qpos[3:7]
        if d.qpos[2] < 0.5 * mac.hip_height() or 1 - 2 * (x * x + y * y) < 0.7:
            return f"FELL at {d.time:4.2f} s", None, peak_knee
    return "up", (d.qpos[0] - x_s) / (T_END - T_STEADY) * 3.6, peak_knee


print(f"mass {sum(mac.load()[0].body_mass):.2f} kg, gen parts {'on' if mac.GEN else 'off'}, cap {mac.TAU_MAX:.0f} Nm, no-load {mac.W_MAX:.0f} rad/s")
for v, t, hgt in GRID:
    state, kmh, pk = one(v, t, hgt)
    spd = f"{kmh:5.1f} km/h" if kmh is not None else "    -     "
    print(f"cmd {v:4.2f} m/s ({v*3.6:4.1f} km/h)  period {t:.2f}  lift {hgt:.2f}  {state:14s} steady {spd}  peak knee {pk:5.1f} Nm")
