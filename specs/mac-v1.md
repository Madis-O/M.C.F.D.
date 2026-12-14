# mac v1 specs

**V1 = pure approximate.** Every number here is a starting guess. Biomimicry + generative design will move mass and size later, so nothing is final.

**V1 = paper design, no budget cap at all just what I want. V2 = the realistic one that gets built (cheap Alibaba drone motors, smaller, tested first and so on).**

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
- V1 needs ~7-8 Nm peak at the motor (6:1 gives ~45 Nm at the joint)
- V1 is spec'd by requirement, not by part: ~7.5 Nm peak at the motor, ~100 mm wide pancake, ~0.5 kg, low KV, 24 V
- Reference only: MN8014 (392 g, 52 A peak, ~5 Nm at KV100) gives ~30 Nm at the joint, MN8017 (453 g) maybe ~36 Nm, so V1 wants a wider stator than both. Real part gets picked in V2
- V2 idea: BE8108 class (240 g, ~77-100 EUR), Mini Cheetah size torque, so smaller dog. Order one sample and bench test first

## //Electronics
- 24 V (6S) for v1, 48 V (12S) later once v1 proves itself for V2. Playing it safe.
- Parts rated ~40-60 V for back-EMF spikes (as learned by my Odradek project)
- Own driver on every motor, CAN bus linked up, one bus per leg
- V1 driver reference: MIT Mini Cheetah open source driver (loose, not locked). V2 might swap to an off-the-shelf FOC driver
- Brain: Raspberry Pi 4 for v1 (cheap to lose if Mac falls), Orin Nano later for vision or bigger policies
- Pi boots from SD with a read-only root, clean shutdown protects the card (no SSD, price and hat space)
- ESP32 watchdog on the CAN bus with its own small battery, can send "sit down" itself without the Pi
- Small battery also feeds the Pi for a safe shutdown, through a power-path / ideal-diode chip so the two batteries never feed each other
- Pi watches battery voltage and sits Mac down early, well before the 20% reserve runs out

## //Controls (PS5)
- R2 / L2 analog: forward / backward, speed by squeeze
- Left stick X: turn. Right stick X (sidestep) left out for v1
- Triangle: kill, controlled sit-down then motors go limp
- PS button: arm and safe shutdown, arming is a deliberate hold (~1 s)
- States: OFF > ARMED (sitting, motors limp) > STANDING > MOVING
- Ramp on speed changes, deadzones on sticks, releasing both triggers = stop and stand
- Speed stages (walk > trot > full send) cap what a full squeeze means, changed live with the D-pad, safety guarded: hold up 3 s to go up a stage, quick tap down to go down (slowing is always safe)
- Controller link lost: ~0.3-0.5 s then sit down, shutdown sequence after. Pi heartbeat to the watchdog is also a fraction of a second, not 5 s
- Last resort hard power cut: big physical switch on the back, cuts the main battery from the motors. Pi and ESP32 stay on their own battery for a clean shutdown. Last resort only, after triangle's controlled sit

## //Battery
- Power budget: ~450 W average (rough-ass guess guess, Cheetah 3 CoT math says ~300 W)
- Baseline 30 min run time: one ~13 Ah 6S pack, approx ~1.8 kg
- Stretch for maybe V2: 1 hour: two packs, ~25 Ah total, Approx ~3.5 kg
- Bay holds 2 packs, run with 1 until 2 seems good and ill add that to V2.
- Keep ~20% in reserve so the kill switch can still sit Mac down so crashes wont occur

## //Mass budget (approx)
- 12 actuators (motor + 6:1 gearbox + driver + housing), ~0.8 kg each: ~9.6 kg
- Battery (one 6S ~13 Ah): ~1.8 kg
- Body frame: ~3 kg
- Legs and feet: ~2 kg
- Roll cage: ~1.5 kg
- Pi, ESP32, wiring, fasteners: ~2 kg
- Sum ~20 kg, +25% margin = ~25 kg. Holds with ONE battery, second pack pushes it to ~27 kg

## //Leg (Phase 4)
- Generative design, not hand CAD (and not GenXPRMNT, resolution too low)
- Tool: FEniTop (FEniCSx + PyVista, smooth STL out). No Windows packages, so Docker or WSL
- Inputs: design space, keep-out regions (motor mounts, bearing seats), load ~370 N peak at the foot, material, volume fraction
- Parts to generate: thigh, shin, ab/ad bracket

## //Next
- Kill switch wiring and potentially more
- Phase 4 in progress: decide how the knee motor drives the shin, then generate the thigh first
