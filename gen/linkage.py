#linkage.py  Knee 4-bar: crank at the hip, rod along the thigh, lever on the shin
# Parallelogram, so knee angle = crank angle 1:1. Works out lever angle, rod force over the knee range, dead centres, and the pin loads the thigh + shin see.
# 2D in the leg plane: x forward, z up, rotation about +y same as MuJoCo. Run it to print the numbers.
import math
import numpy as np

L_THIGH = L_SHIN = 0.25
R_LEVER = 0.040                 # crank = lever radius, m
Q_MIN, Q_MAX = -2.3, -0.6       # knee range it has to cover: crouch .. 10 km/h trot swing (-1.90 .. -0.80) + margin
Q_MID = 0.5 * (Q_MIN + Q_MAX)
ALPHA = Q_MID                   # lever angle in the shin frame, puts the lever square to the rod mid-range
TAU_CAP = 60.0                  # Nm knee cap
DEAD_LIMIT = math.radians(20)   # closer than this to dead centre = no go
E_ROD = 70e9


def rot(q, v):
    """rotate (x, z) about +y by q, MuJoCo sign"""
    c, s = math.cos(q), math.sin(q)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def lever_in_thigh(q):
    """lever (= crank) vector in the thigh frame at knee angle q"""
    return rot(q, R_LEVER * np.array([math.cos(ALPHA), math.sin(ALPHA)]))


def transmission(q):
    """angle between lever and rod, 0..90 deg. 90 = perfect, 0 = dead centre"""
    l = lever_in_thigh(q)
    return math.acos(min(1.0, abs(l[1]) / R_LEVER))  # rod runs along thigh z


def rod_force(tau, q):
    """axial rod force (N, + = tension) for knee torque tau at angle q"""
    l = lever_in_thigh(q)
    # rod pulls along thigh +z (up toward the crank). torque about y from force (0, F) at l: tau_y = z*Fx - x*Fz = -x*F
    return -tau / l[0]


def shin_loads(q, f_foot):
    """foot force (thigh frame, x z) -> rod force and knee pin force on the shin, from shin moment balance about the knee"""
    foot = rot(q, np.array([0.0, -L_SHIN]))
    tau_foot = foot[1] * f_foot[0] - foot[0] * f_foot[1]      # moment of foot force about knee (y)
    fr = rod_force(-tau_foot, q)                              # rod has to cancel it
    f_rod = np.array([0.0, fr])
    f_pin = -(f_foot + f_rod)                                 # what the thigh pushes on the shin through the knee pin
    return fr, f_rod, f_pin, -tau_foot


def thigh_pose_from_foot(x, z):
    """same IK as sim/trot.py, foot under hip -> hip, knee"""
    r = min(math.hypot(x, z), 2 * L_THIGH * 0.999)
    beta = math.acos(r / (2 * L_THIGH))
    return math.atan2(-x, -z) + beta, -2 * beta


def check():
    qs = np.linspace(Q_MIN, Q_MAX, 200)
    th = np.array([transmission(q) for q in qs])
    worst = qs[np.argmin(th)]
    tmin = math.degrees(np.min(th))
    fmax = max(abs(rod_force(TAU_CAP, q)) for q in qs)
    print(f"knee range {Q_MIN:.2f} .. {Q_MAX:.2f} rad, lever {R_LEVER*1000:.0f} mm at {math.degrees(ALPHA):.0f} deg in the shin frame")
    print(f"transmission angle worst {tmin:.0f} deg at q = {worst:.2f} (dead centre = 0)")
    print(f"rod force at {TAU_CAP:.0f} Nm cap, worst angle: {fmax:.0f} N")
    # Euler, pinned-pinned, solid AlSi10Mg rod. SF 3 to match the 3x structural loads
    d = (64 * 3 * fmax * L_THIGH ** 2 / (math.pi ** 3 * E_ROD)) ** 0.25
    print(f"rod buckling: solid rod >= {d*1000:.1f} mm dia for SF 3 (or a CF tube, it's just a 2-force member)")
    if math.radians(tmin) < DEAD_LIMIT:
        raise SystemExit(f"FAILED: transmission angle {tmin:.0f} deg in range, too close to dead centre")
    return fmax



F_DESIGN = 1100.0   # N at the foot, 3x the ~370 N spec peak
MU = 0.3            # fore-aft / sideways share of the vertical load
KNOCK = 0.5 * F_DESIGN   # N sideways at the foot, recheck only


def load_cases(knock=False):
    """structural cases for thigh + shin. each: name, knee angle q, in-plane foot force in the THIGH frame (x, z), sideways force y.
    crouch is sized off 3x the knee cap instead of the foot load, that's where the rod hits its worst angle"""
    cases = []
    for name, (x, z), (fx, fz), fy in [("stand", (0.0, -0.39), (0, F_DESIGN), 0.0),
                                       ("brake", (0.12, -0.39), (-MU * F_DESIGN, F_DESIGN), 0.0),
                                       ("push", (-0.12, -0.39), (MU * F_DESIGN, F_DESIGN), 0.0),
                                       ("side", (0.0, -0.39), (0, F_DESIGN), MU * F_DESIGN)]:
        qh, q = thigh_pose_from_foot(x, z)
        cases.append((name, q, rot(-qh, np.array([fx, fz], float)), fy))
    q = Q_MIN                                       # crouch, foot under hip, knee at 3x cap
    qh = -q / 2
    arm = L_SHIN * math.sin(-q / 2)
    cases.append(("crouch", q, rot(-qh, np.array([0.0, 3 * TAU_CAP / arm])), 0.0))
    if knock:                                       # leg whacked from the side mid-stance, no vertical. my guess at half the design load
        qh, q = thigh_pose_from_foot(0.0, -0.39)
        cases.append(("knock", q, np.zeros(2), KNOCK))
    return cases


def print_cases():
    for name, q, f, fy in load_cases():
        fr, _, fp, tau = shin_loads(q, f)
        print(f"  {name:6s} q {q:5.2f}  foot {np.round(f)} y {fy:.0f} N  knee tau {tau:4.0f} Nm  rod {fr:6.0f} N  pin on shin {np.round(fp)}")

if __name__ == "__main__":
    check()
    print_cases()
