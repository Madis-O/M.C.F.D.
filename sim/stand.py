"""
stand.py: does Mac stand, and what torque does the knee actually see?
usage: python sim/stand.py [ext] [drop_m]
  ext   standing height / full leg length, default from mac.py (0.78)
  drop  start this many metres above the floor, to see landing torques
"""
import sys
import numpy as np
import mujoco
import mac

ext = float(sys.argv[1]) if len(sys.argv) > 1 else mac.EXT
drop = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

m, d = mac.load(ext, drop)
tgt = mac.targets(m, ext)

peak = {j: 0.0 for j in ("ab", "hip", "knee")}
t_end = 3.0
while d.time < t_end:
    mac.drive(m, d, tgt)
    mujoco.mj_step(m, d)
    for i in range(m.nu):
        j = m.actuator(i).name.split("_")[1]
        peak[j] = max(peak[j], abs(d.actuator_force[i]))

z = d.qpos[2]
tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2), -1, 1))))
print(f"ext {ext:.2f}  hip height {mac.hip_height(ext):.3f} m  drop {drop:.2f} m")
print(f"after {t_end:.0f} s: body z {z:.3f} m, tilt {tilt:.1f} deg, mass {sum(m.body_mass):.1f} kg")
for j, v in peak.items():
    flag = "  <-- AT LIMIT" if v >= mac.JOINT_TORQUE - 0.5 else ""
    print(f"peak {j:5s} torque {v:5.1f} Nm (limit {mac.JOINT_TORQUE:.0f}){flag}")
if z < 0.5 * mac.hip_height(ext) or tilt > 20:
    sys.exit("FAILED, Mac fell over")  # fail loud
