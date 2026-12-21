# M.C.F.D.

*Mechanical Canine `Um05eUlFUmxjSEpsYzNOcGIyND0=`. Em-Cee-Eff-Dee. "Mac" for nickname cus MCFD can get tiring*

My own robot dog. Paper design for now, real if the budget lets me. Minimum goal: it walks. Everything after that is iteration.

Every structural part is grown by [HEPHAESTUS](https://github.com/Madis-O/HEPHAESTUS) (my own generative engineering engine) instead of drawn by hand, then the whole dog gets taught to walk with RL in sim. Still a work in progress so bear with me !!

![Mac in sim with his HEPHAESTUS parts on: walking, crab walk, junk field, 10 cm stairs](media/mac.gif)

*Trained policy, plain MuJoCo, no cherry picking. Those are the actual HEPHAESTUS parts, not concept art. Blind, no camera, it feels the stairs with its feet.*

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

## What it does

Three pieces that feed each other: parts -> sim -> walking policy -> me driving it with a DualSense.

- [HEPHAESTUS](https://github.com/Madis-O/HEPHAESTUS): grows the body frame, thighs, shins and ab/ad brackets
- `gen/`: the first try at that, a plain python SIMP solver (PCG + AMG). Ancient now, kept for the sim masses
- `sim/`: MuJoCo model of Mac built from a handful of numbers, masses come straight from the STLs
- `train/`: RL walking in Isaac Lab (Newton / MuJoCo-Warp, headless, fits in 12 GB), rsl_rl PPO
- `train/pilot.py`: drop into the MuJoCo viewer and drive him yourself

No real hardware yet, no motor picked (100x40 mm pancake placeholder), and the sim is blind so no height map.

## Parts

Fill a box with aluminium, push the real loads through it (stand, brake, push, sideways knock), delete whatever isn't carrying anything. All grown in HEPHAESTUS, 2-2.5 mm voxels, checked on its own FEA. Knee is driven by a 4-bar pushrod from the hip, so the thigh only takes bending (`gen/linkage.py`).

| Part | Mass | Worst case safety factor |
|---|---|---|
| Body frame | 4.64 kg | 1.8 (sideways knock) |
| Thigh | 0.58 kg | 2.7 |
| Shin | 0.28 kg | 2.5 |
| Ab/ad bracket | 0.47 kg | 6.3 |

Body loads have no 3x design factor in them yet, so that 1.8 is thinner than it looks. No fatigue or buckling checks either.

Heads up: the sim (and the policy in the gif) still runs on the old `gen/` masses, 25.6 kg. With these parts he's ~29 kg, so the HEPHAESTUS meshes are looks only for now until I retrain on the real numbers.

## Walking

45 obs in, 12 joint targets out, 50 Hz. The motor model has the 60 Nm cap and the back-EMF line so it can't learn torque the real motor doesn't have. Left-right mirror, soft joints (KP 80), rough terrain curriculum.

Every policy gets checked again in plain MuJoCo (`sim/mac.py`) before I trust it, a different physics engine than the one it trained in:

| Test | Falls |
|---|---|
| Flat, up to 10 km/h, 1 m/s shoves | 0 / 100 |
| Junk field (2-10 cm blocks), same | 1 / 60 |
| 6 cm stairs | walks right up |
| 10 cm stairs | needs a run-up, stalls at the first step otherwise |

Clean diagonal trot, ~7 cm foot lift, rear legs swing under the hips (took a whole night to stop him using them as kickstands lol).

## Drive

`train/pilot.py` puts Mac in the MuJoCo viewer and hands me the DualSense. Same scheme the real one will use:

- Hold PS: wake up + stand. Tap PS: sit down + off
- R2 / L2: forward / back, analog. Left stick: turn
- Triangle: kill switch, motors off
- Pad drops out: sits down by itself

`TERRAIN=playground` gives a walled lap with a slalom, two ramps, two staircases, a junk field and crates + a ball to shove around.

## Platforms

- Windows: everything here runs on my G16 (RTX, 12 GB)
- Linux: `gen/` and `sim/` should be fine, `train/` untested
- macOS: `gen/` and `sim/` only, Isaac Lab needs an NVIDIA card

## Install

Two envs. A plain venv for parts and sim, and Isaac Lab's own uv env for training (cloned next to this repo, `Project cunt/IsaacLab`).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r sim/requirements.txt -r gen/requirements.txt
```

Isaac Lab: their "automatic setup with uv" install, Newton backend. Then `pygame` into that env for the DualSense. The gif (`train/reel.py`) wants HEPHAESTUS cloned next to this repo too, it grabs the part meshes from there.

## Quick start

```powershell
python sim/stand.py                  # does he stand, what does the knee see
python gen/topopt_thigh.py           # grow a thigh -> gen/out
python gen/to_sim.py                 # STL masses -> sim

cd train
$env:MAC_KP="80,2"; $env:TERRAIN="playground"
uv run --project ../../IsaacLab --extra importers python pilot.py <policy.pt>   # drive him
```

Trained policies aren't in the repo (checkpoints stay local), so train your own with `train/run.py` first.

## Layout

- `gen/`: first gen topology optimiser, mesher, stress checks, the 4-bar knee
- `sim/`: MuJoCo model, stand test, open loop trot
- `train/`: Isaac Lab env, rewards, training, MuJoCo checks, pilot, playground
- `media/`: the gif up top
- `notes/`, `specs/`, `refs/`: research and the v1 spec

## Status

Sprout. Parts generated, sim walks and drives, real hardware still paper.

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
