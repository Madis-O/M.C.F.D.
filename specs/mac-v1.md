# mac v1 specs

**V1 = pure approximate.** Every number here is a starting guess. Biomimicry + generative design will move mass and size later, so nothing is final.

## //Body
- Mass: ~25 kg (approx)
- Hip height: ~0.45 m (approx)
- Thigh: ~0.25 m (approx)
- Shin: ~0.25 m (approx)
- Speed target: 10 km/h trot (~2.78 m/s)

## //Why these numbers
- Froude number at 10 km/h and 0.45 m = ~1.75, middle of the trot band (~0.5 to ~2.5)
- Equal thigh and shin, same as Mini Cheetah and Spot
- Peak leg force guess: ~1.5x body weight (~370 N)
- Knee torque at that peak, normal stance: ~40 Nm, deepest crouch would be ~90 Nm

## //Joints
- 3 motors per leg: ab/ad (sideways), hip, knee. All the same motor for the sake of modularity and it's a common consensus on other quadrupeds
- Sized for the normal working range, ~40-50 Nm at the joint
- Software blocks crouches deeper than that to save energy and load on motors
- 6:1 single stage planetary, ~8 Nm peak at the motor
- Higher ratio costs sensing (reflected inertia goes up with ratio squared), so nope

## //Motor
- Wide, low-KV pancake, hacked from a drone motor (thanks G###)
- Bigger and wider over more current (~80 A peak at KV100 is too much)
- Cooling is a known weak spot, a drone motor expects prop airflow so we gotta lessen Amperage

## //Electronics
- 24 V (6S) for v1, 48 V (12S) later once v1 proves itself for V2. Playing it safe.
- Parts rated ~40-60 V for back-EMF spikes (as learned by my Odradek project)
- Own driver on every motor, CAN bus linked up, one bus per leg

## //Battery
- Power budget: ~450 W average (rough-ass guess guess, Cheetah 3 CoT math says ~300 W)
- Baseline 30 min run time: one ~13 Ah 6S pack, approx ~1.8 kg
- Stretch for maybe V2: 1 hour: two packs, ~25 Ah total, Approx ~3.5 kg
- Bay holds 2 packs, run with 1 until 2 seems good and ill add that to V2.
- Keep ~20% in reserve so the kill switch can still sit Mac down so crashes wont occur

## //Next
- Electronics: main computer, driver boards, kill switch wiring and potentially more
