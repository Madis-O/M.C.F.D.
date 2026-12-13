#validate.py  Sanity checks on the Mac env before any training
# 1) zero action holds the stand  2) random actions give no NaNs  3) reward terms look sane  4) torque never past the cap, checked every physics step. exits non-zero on any fail.
# usage (from IsaacLab/): uv run --extra importers python ../MCFD/train/validate.py [--num_envs 64] [--task Mac-Velocity-Rough]
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import gymnasium as gym
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", default="Mac-Velocity-Flat")
parser.add_argument("--seconds", type=float, default=4.0)
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]   # hydra in resolve_task_config reads argv again and chokes on ours

import mac_task  # noqa: E402  registers Mac-Velocity-Flat
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from mac_actuator import MacMotor  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = args.task
fails = []

# record the worst torque out of every single clip call, not just the last substep
peak = {"t": 0.0}
_clip = MacMotor._clip_effort
def _spy(self, effort, joint_vel):  # noqa: E302
    out = _clip(self, effort, joint_vel)
    peak["t"] = max(peak["t"], float(out.abs().max()))
    return out
MacMotor._clip_effort = _spy  # noqa: E305


def check(name, ok, msg):
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {msg}", flush=True)
    if not ok:
        fails.append(name)


env_cfg, _ = resolve_task_config(TASK, "")
ROUGH = env_cfg.scene.terrain.terrain_type == "generator"   # by the ground it walks on, not the name. clean gait is rough too
env_cfg.scene.num_envs = args.num_envs
# phase 1 wants a clean stand: no pushes, no launch velocity, joints start exactly on the pose
env_cfg.events.push_robot = None
env_cfg.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

with launch_simulation(env_cfg, args):
    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    obs, _ = env.reset()
    z_spawn = robot.data.root_pos_w.torch[:, 2].clone()   # on rough ground every env starts at its own height
    o = obs["policy"]
    n_obs = 47 if "Clock" in TASK else 45                 # clock adds sin/cos of the beat
    check("obs size", o.shape[1] == n_obs, f"{tuple(o.shape)}, want (n, {n_obs})")
    check("action size", u.action_manager.action.shape[1] == 12, f"{u.action_manager.total_action_dim} actions")
    steps = int(args.seconds / u.step_dt)
    tau_cap = robot.actuators["legs"].actuator_effort_limit.max().item()
    print(f"policy dt {u.step_dt*1000:.0f} ms, physics dt {u.physics_dt*1000:.1f} ms, cap {tau_cap:.0f} Nm, {steps} steps per phase")

    # --- 1: zero action ---
    zero = torch.zeros(u.num_envs, 12, device=u.device)
    term0 = 0
    for _ in range(steps):
        obs, rew, term, trunc, _ = env.step(zero)
        term0 += int(term.sum())
    z = robot.data.root_pos_w.torch[:, 2]
    tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))   # a hair over 1.0 when dead level = nan
    dq = (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch).abs().max()
    target = mac_task.mac.hip_height() + 0.02
    sag = (z_spawn - z) if ROUGH else (target - z)
    tilt_ok = 15 if ROUGH else 5                           # standing on a stair edge or slope tilts it a bit
    sag_ok = 0.10 if ROUGH else 0.05                       # rough: spawned over a dip it settles a few cm, that's not sagging
    term_ok = 0.01 * u.num_envs if ROUGH else 0          # rough: unseeded, now and then one spawns on a stair edge and tips
    check("zero action stands", term0 <= term_ok and sag.abs().max() < sag_ok and tilt.max() < tilt_ok,
          f"{term0} terminations, sag {sag.min():.3f}..{sag.max():.3f} m, tilt max {tilt.max():.1f} deg (ok < {tilt_ok}), joint drift {dq:.3f} rad")
    check("zero action finite", bool(torch.isfinite(obs["policy"]).all()), "obs finite")
    feet = SceneEntityCfg("robot", body_names=["FL_shin", "RR_shin", "FR_shin", "RL_shin"], preserve_order=True)
    feet.resolve(u.scene)
    sole = mac_task.foot_state(u, feet)[0][..., 2] - mac_task.FOOT_R
    if "under_hips" in u.reward_manager.active_terms:   # spot task: posture terms should be ~0 on the stand pose
        hc = u.reward_manager.get_term_cfg("height").params
        herr = mac_task.body_height_feet(u, hc["asset_cfg"], hc["sensor_cfg"]).sqrt()
        uh = mac_task.feet_under_hips(u, hc["asset_cfg"], hc["sensor_cfg"])
        check("posture terms at stand", bool(herr.median() < 0.03 and uh.median() < 0.01),
              f"height error median {herr.median():.3f} m, feet-under-hips median {uh.median():.4f} m^2 (want ~0)")
        import mac_symmetry
        names = list(robot.joint_names)
        from tensordict import TensorDict
        obs = TensorDict(dict(obs), batch_size=[obs["policy"].shape[0]])   # rsl_rl hands it a TensorDict in training
        o2, a2 = mac_symmetry.compute_symmetric_states(env, obs, u.action_manager.action)
        n = obs["policy"].shape[0]
        o3, a3 = mac_symmetry.compute_symmetric_states(env, o2[n:], a2[n:])
        perm, _ = mac_symmetry._joint_perm_sign(names, "cpu")
        mapped = {names[i]: names[perm[i]] for i in range(len(names))}
        ok = (torch.allclose(o3["policy"][n:], obs["policy"]) and torch.allclose(a3[n:], u.action_manager.action)
              and mapped["FL_ab"] == "FR_ab" and mapped["RL_knee"] == "RR_knee" and mapped["RR_hip"] == "RL_hip")
        check("mirror", ok, f"mirror twice = original, FL<->FR RL<->RR ({mapped['FL_ab']}, {mapped['RL_knee']})")
    if ROUGH:
        print(f"     foot soles {sole.min():.3f}..{sole.max():.3f} m (rough ground, just a look)")
    else:
        check("foot point", bool(sole.abs().max() < 0.01), f"soles {sole.min():.3f}..{sole.max():.3f} m above the floor standing, want ~0")
    print(f"     peak torque holding the stand {peak['t']:.1f} Nm (mac.py stand says ~13 Nm knee)")

    # --- 2 + 3: random actions, all DR back on via resets ---
    peak["t"] = 0.0
    sums = torch.zeros(len(u.reward_manager.active_terms), device=u.device)
    nan, resets = False, 0
    for _ in range(steps):
        a = 2 * torch.rand(u.num_envs, 12, device=u.device) - 1
        obs, rew, term, trunc, _ = env.step(a)
        nan |= not bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all())
        sums += u.reward_manager._step_reward.mean(0)
        resets += int((term | trunc).sum())
    check("random no NaN", not nan, f"{resets} resets in {steps} steps x {u.num_envs} envs")
    print("     reward terms, mean weighted value per step under random actions:")
    for n, v in zip(u.reward_manager.active_terms, (sums / steps).tolist()):
        print(f"       {n:24s} {v:10.4f}")
    check("reward terms finite", bool(torch.isfinite(sums).all()), "all terms finite")

    # --- 4: torque cap ---
    check("torque cap", peak["t"] <= tau_cap + 1e-4, f"peak {peak['t']:.2f} Nm over every physics step, cap {tau_cap:.0f}")
    env.close()

if fails:
    sys.exit(f"VALIDATION FAILED: {', '.join(fails)}")
print("all checks passed")
