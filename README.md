# M.C.F.D.

*Mechanical Canine `Um05eUlFUmxjSEpsYzNOcGIyND0=`. Em-Cee-Eff-Dee. "Mac" for nickname cus MCFD can get tiring*

My own robot dog. Paper design for now, real if the budget lets me. Minimum goal: it walks. Everything after that is iteration.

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

## Status

Seed. Notes, a MuJoCo sim and the first generated parts.
