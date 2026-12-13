#gait_clock.py  The step clock
# One shared beat for training and the MuJoCo players: phase 0..1 at F_GAIT, diagonal pairs half a beat apart.
import numpy as np

F_GAIT = 2.5                         # Hz, full stride. Spot-ish trot, the old policies did ~3-3.8 and looked busy
OFFSET = np.array([0.0, 0.0, 0.5, 0.5])   # feet FL RR FR RL: diagonals together, pairs opposite


def clock(t):
    """sin/cos of the beat at time t (s). what the policy sees"""
    p = 2 * np.pi * F_GAIT * t
    return np.array([np.sin(p), np.cos(p)])
