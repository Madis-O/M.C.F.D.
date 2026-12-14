# M.C.F.D.

*Mechanical Canine `Um05eUlFUmxjSEpsYzNOcGIyND0=`. Em-Cee-Eff-Dee. "Mac" for nickname cus MCFD can get tiring*

My own robot dog. Paper design for now, real if the budget lets me. Minimum goal: it walks. Everything after that is iteration.

![Mac in sim: walking, crab walk, junk field, 10 cm stairs](media/mac.gif)

*Trained policy, plain MuJoCo, no cherry picking. Blind, no camera, it feels the stairs with its feet.*

## The Idea

Not reinventing the wheel. Nobody compiles their own kernel, Linux is layered, so Mac is too. Boston Dynamics and MIT already rinsed and repeated till failure (or success), so I base off them aggressively and only make my own where it's actually mine.

## The Stack

- **SpotMini (2016)**: size class, all electric, the skeletal look
- **Spot**: packaging, layout, same joint module everywhere
- **WildCat (2013)**: gait, flexing spine, raw mechanical soul
- **MIT Cheetah / Mini Cheetah**: actuators, durability, blind locomotion, RL training

## Rules

- Driven by me (PS5 controller), flat ground only
- Safety first, speed second
- Goal: 10 km/h trot
- Old BD look: guts visible, stealthy silhouette, but it whirs and whines. No silencing foam.

## Gen

Structural parts by topology optimisation, my own SIMP solver (PCG + AMG) in `gen/`. Body frame, thigh, shin, ab/ad bracket, smooth STLs in `gen/out/`. Knee is a 4-bar pushrod, see `gen/linkage.py`.

## Train

RL walking in Isaac Lab (Newton / MuJoCo-Warp physics, headless, fits in 12 GB), rsl_rl PPO, all in `train/`. 45 obs in, 12 joint targets out, 50 Hz. Motor model with the 60 Nm cap and back-EMF line so it can't learn torque the real motor doesn't have. Left-right mirror, soft joints (KP 80), rough terrain curriculum.

Every policy gets checked again in plain MuJoCo (`sim/mac.py`) before I trust it. Best one right now: 0/100 falls on flat with shoves up to 10 km/h, 1/60 on a 2-10 cm junk field, clean diagonal trot, ~7 cm foot lift.

## Drive

`train/pilot.py` puts Mac in the MuJoCo viewer and hands me the DualSense. `TERRAIN=playground` for a walled lap with a slalom, ramps, stairs, junk and stuff to shove.

- Hold PS: wake up + stand. Tap PS: sit down + off
- R2 / L2: forward / back, analog. Left stick: turn
- Triangle: kill switch, motors off
- Pad drops out: sits down by itself

## Status

Sprout. Parts generated, sim walks and drives, real hardware still paper.
