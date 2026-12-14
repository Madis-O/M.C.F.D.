#mac_task.py  Mac flat-ground velocity task for Isaac Lab, Newton/MJWarp
# Stock locomotion velocity env with Mac swapped in: 45 obs (no lin vel, no height scan), 12 joint position actions, Mac's motor, speed curriculum 2.8 -> 4.2 m/s. Registers Mac-Velocity-Flat.
import gymnasium as gym
import mujoco
import os
import torch

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
import isaaclab.utils.math as math_utils
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
from isaaclab_tasks.contrib.velocity.config.spot import mdp as spot_mdp
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg

import gait_clock
import mac_asset
import mac_symmetry
from mac_asset import mac

PHYS_DT = mujoco.MjModel.from_xml_string(mac.mjcf()).opt.timestep   # whatever mac.py steps at (1 ms)
SUBSTEPS = 2
SIM_DT = PHYS_DT * SUBSTEPS        # actuator updates every 2 ms. explicit PD with KD 10 on ~0.025 kg m^2 goes unstable much past 4 ms
DECIMATION = 10                    # 50 Hz policy
LATENCY = 0.020                    # s, max action latency
V_START, V_MAX = 2.8, 4.2          # 10 km/h first, 15 km/h stretch


def speed_levels(env, env_ids, term="track_lin_vel_xy_exp", step=0.1, good=0.9, v_max=V_MAX):   # 0.9 with std 1.0 = within ~0.3 m/s
    """push the forward speed range up once tracking is decent. legged_gym style"""
    if not isinstance(env_ids, slice) and len(env_ids) == 0:   # first reset hands over a slice for everyone
        return V_START
    rng = env.command_manager.get_term("base_velocity").cfg.ranges
    if env.common_step_counter % int(env.max_episode_length) != 0:
        return rng.lin_vel_x[1]   # judge once per episode length, not on every lucky little reset batch. it ratcheted on noise before
    w = env.reward_manager.get_term_cfg(term).weight
    done = env.reward_manager._episode_sums[term][env_ids].mean() / env.max_episode_length_s
    if done > good * w:
        rng.lin_vel_x = (rng.lin_vel_x[0], min(rng.lin_vel_x[1] + step, v_max))
    return rng.lin_vel_x[1]


def motor_power(env):
    """mechanical power the motors put in, W. only the pushing part, braking doesn't come back as charge here"""
    r = env.scene["robot"].data
    return (r.applied_torque.torch * r.joint_vel.torch).clamp(min=0).sum(dim=1)


def blew_up(env, limit=60.0, v_body=20.0):
    """a sim that went numerically bad: NaN anywhere, joints past 60 rad/s (motor tops out at 30) or the body past 20 m/s. reset it
    100 rad/s was too late, one env got to huge-but-finite numbers first and poisoned the PPO update (std < 0 crash, rough run 2)"""
    r = env.scene["robot"].data
    st = torch.cat([r.root_pos_w.torch, r.root_lin_vel_b.torch, r.joint_pos.torch, r.joint_vel.torch], dim=1)
    return (~torch.isfinite(st).all(dim=1) | (r.joint_vel.torch.abs() > limit).any(dim=1)
            | (r.root_lin_vel_b.torch.norm(dim=1) > v_body))


@configclass
class MacRewards(RewardsCfg):
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": mac.hip_height() + 0.02})
    # without this every step is net negative so flipping over early is the "best" policy. first run learned exactly that
    termination = RewTerm(func=mdp.is_terminated, weight=-200.0)


@configclass
class MacFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    rewards: MacRewards = MacRewards()

    def __post_init__(self):
        super().__post_init__()
        # physics: Newton MJWarp, same 1 ms physics step as mac.py
        self.sim.dt = SIM_DT
        self.decimation = DECIMATION
        self.sim.render_interval = DECIMATION
        mj = self.sim.physics.newton_mjwarp
        mj.num_substeps = SUBSTEPS
        mj.solver_cfg.njmax = 200    # 80 overflowed on ~1 in 6 steps overnight = dropped contacts
        mj.solver_cfg.nconmax = 64
        self.sim.physics.default = mj
        self.sim.use_newton_actuators = False   # Newton's native path can't run MacMotor, keep the clip in Python
        # scene: flat, Mac, no height scan
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.curriculum.terrain_levels = None
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"   # converter nests the links under Geometry/body/...
        self.scene.robot = mac_asset.robot_cfg(min_delay=0, max_delay=round(LATENCY / SIM_DT))
        # obs: 3 ang vel + 3 gravity + 3 cmd + 12 pos + 12 vel + 12 last action = 45
        self.observations.policy.base_lin_vel = None
        for term in ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"):
            getattr(self.observations.policy, term).clip = (-100.0, 100.0)   # legged_gym style, a blown-up env can't feed 1e9s into PPO
        self.observations.policy.height_scan = None
        # actions: offsets around the stand pose
        self.actions.joint_pos.scale = 0.25
        # commands: forward first, curriculum stretches it
        r = self.commands.base_velocity.ranges
        r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (-1.5, V_START), (-1.0, 1.0), (-2.0, 2.0)   # not a drag racer: crab, reverse, spin
        cmd = self.commands.base_velocity
        cmd.rel_heading_envs = 0.5        # half chase a heading (turn around), half get a raw yaw rate (spin on the spot)
        cmd.rel_standing_envs = 0.1       # and some just have to stand still nicely
        cmd.resampling_time_range = (4.0, 8.0)   # change of plan a few times per episode, so it learns the transitions too
        self.rewards.track_ang_vel_z_exp.weight = 1.0   # turning counts as much as going forward now
        self.curriculum.speed = CurrTerm(func=speed_levels)
        # rewards
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.dof_torques_l2.weight = -1.0e-5
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.dof_pos_limits.weight = -1.0
        self.rewards.feet_air_time.weight = 0.5   # 0.25 left it shuffling, feet barely off the ground
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_shin"   # foot sphere sits on the shin body
        self.rewards.feet_air_time.params["threshold"] = 0.1   # trot period ~0.2 s so a swing is ~0.1 s. 0.3 punished every real step
        # std 0.5 is for 1 m/s dogs. at 2.8 m/s commands that gives no gradient and standing still wins
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_lin_vel_xy_exp.params["std"] = 1.0
        self.rewards.dof_acc_l2.weight = -1.0e-7               # was the biggest penalty, light legs spin up fast
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_thigh"
        # terminations: body on the ground or tipped past ~45 deg
        self.terminations.base_contact.params["sensor_cfg"].body_names = "body"
        self.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
        self.terminations.blew_up = DoneTerm(func=blew_up)   # rough run 1 died on a NaN reward at iter 6677
        # domain randomisation
        self.events.physics_material.params["static_friction_range"] = (0.5, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.4, 1.0)
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass, mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "mass_distribution_params": (0.9, 1.1),
                    "operation": "scale", "distribution": "uniform"},
        )
        self.events.base_com.params["asset_cfg"].body_names = "body"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "body"
        self.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}   # real knocks, stable beats fast
        self.events.push_robot.interval_range_s = (5.0, 10.0)
        self.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)


@configclass
class MacPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "mac_flat"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(hidden_dims=[256, 128, 128], activation="elu", obs_normalization=False,
                             distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
    )


gym.register(
    id="Mac-Velocity-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:MacFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}:MacPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


@configclass
class MacRoughEnvCfg(MacFlatEnvCfg):
    """same Mac, same 45 obs (blind, no height scanner), on stairs/boxes/bumps/slopes with a terrain curriculum"""

    def __post_init__(self):
        super().__post_init__()
        import copy
        from isaaclab.terrains import MeshPlaneTerrainCfg
        from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
        gen = copy.deepcopy(ROUGH_TERRAINS_CFG)
        t = gen.sub_terrains
        # scaled for a blind 0.4 m tall dog with ~8 cm foot lift. anymal numbers (23 cm stairs) would just be a wall
        t["pyramid_stairs"].step_height_range = (0.03, 0.15)
        t["pyramid_stairs_inv"].step_height_range = (0.03, 0.15)
        t["boxes"].grid_height_range = (0.03, 0.12)
        t["random_rough"].noise_range = (0.02, 0.08)
        t["random_rough"].noise_step = 0.01
        t["flat"] = MeshPlaneTerrainCfg(proportion=0.1)        # keep some floor so it doesn't forget how to run
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = gen
        self.scene.terrain.max_init_terrain_level = 3
        gen.curriculum = True
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
        # height above z=0 means nothing on bumps without a scanner
        self.rewards.base_height_l2 = None
        # stairs and box edges make more contacts per foot
        mj = self.sim.physics.newton_mjwarp
        mj.solver_cfg.njmax = 500    # 300 overflowed within a minute on stairs
        mj.solver_cfg.nconmax = 150


gym.register(
    id="Mac-Velocity-Rough",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:MacRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}:MacPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


V_SPRINT = 7.0                     # 25 km/h. open ended on purpose, we want to see where it tops out


@configclass
class MacSprintEnvCfg(MacFlatEnvCfg):
    """flat, mostly straight ahead, speed curriculum up to 25 km/h, mild energy penalty so it doesn't buy speed with waste"""
    w_max = None

    def __post_init__(self):
        super().__post_init__()
        r = self.commands.base_velocity.ranges
        r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (0.0, V_START), (-0.3, 0.3), (-0.5, 0.5)
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.rel_standing_envs = 0.02
        self.commands.base_velocity.resampling_time_range = (6.0, 10.0)
        self.curriculum.speed = CurrTerm(func=speed_levels, params={"v_max": V_SPRINT})
        self.rewards.motor_power = RewTerm(func=motor_power, weight=-1.0e-4)   # ~1 kW sprinting costs ~0.1/s vs 1.5 for tracking
        if self.w_max:
            self.scene.robot = mac_asset.robot_cfg(min_delay=0, max_delay=round(LATENCY / SIM_DT), w_max=self.w_max)


@configclass
class MacSprintSpecEnvCfg(MacSprintEnvCfg):
    w_max = mac.W_SPEC                 # the spec motor, ~9.9 rad/s instead of 30


for _id, _cfg in (("Mac-Velocity-Sprint", "MacSprintEnvCfg"), ("Mac-Velocity-Sprint-Spec", "MacSprintSpecEnvCfg")):
    gym.register(id=_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": f"{__name__}:{_cfg}", "rsl_rl_cfg_entry_point": f"{__name__}:MacPPORunnerCfg",
                         "default_agent": "rsl_rl"})


V_CLEAN, V_FREE = 2.8, 4.2         # gait rules full strength up to 10 km/h, faded out by 15 km/h


def clean_fade(env, command_name="base_velocity"):
    """1 when cruising, 0 near top speed. sprinting and scrambling may get scrappy, walking may not"""
    v = env.command_manager.get_command(command_name)[:, :2].norm(dim=1)
    return ((V_FREE - v) / (V_FREE - V_CLEAN)).clamp(0, 1) * (v > 0.1)


def trot_sync(env, sensor_cfg, command_name="base_velocity"):
    """diagonal pairs land and lift together, the pairs opposite each other. feet in order FL RR FR RL
    all or nothing: partial credit paid 2/3 for standing with all feet down, so clean run 1 learned to stand still"""
    c = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    ok = (c[:, 0] == c[:, 1]) & (c[:, 2] == c[:, 3]) & (c[:, 0] != c[:, 2])
    return ok.float() * clean_fade(env, command_name)


def foot_held_up(env, sensor_cfg, max_air=0.5):
    """seconds past max_air that any foot hangs in the air. clean run 1 parked a front leg up like a salute: one less foot to slip"""
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time.torch[:, sensor_cfg.body_ids]
    return (air - max_air).clamp(min=0).sum(dim=1)


@configclass
class MacCleanEnvCfg(MacRoughEnvCfg):
    """rough terrain + Spot-ish manners: diagonal trot, even steps, no foot slip, calm body, legs under it"""

    def __post_init__(self):
        super().__post_init__()
        feet = SceneEntityCfg("contact_forces", body_names=["FL_shin", "RR_shin", "FR_shin", "RL_shin"], preserve_order=True)
        R = self.rewards
        R.trot_sync = RewTerm(func=trot_sync, weight=0.5, params={"sensor_cfg": feet})
        R.feet_even = RewTerm(func=mdp.feet_air_time_variance, weight=-0.5,
                              params={"command_name": "base_velocity", "sensor_cfg": feet})
        R.feet_slide = RewTerm(func=mdp.feet_slide, weight=-0.1,
                               params={"sensor_cfg": feet, "asset_cfg": SceneEntityCfg("robot", body_names=feet.body_names, preserve_order=True)})
        R.no_salute = RewTerm(func=foot_held_up, weight=-2.0, params={"sensor_cfg": feet})
        R.legs_under = RewTerm(func=mdp.joint_deviation_l1, weight=-0.1,
                               params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_ab")})
        R.feet_air_time.params["threshold"] = 0.15    # a bit longer, proper steps instead of tapping
        R.ang_vel_xy_l2.weight = -0.1                 # no rocking. run 1 had these 2x harder, plus bounce -4: standing still won
        R.track_lin_vel_xy_exp.weight = 2.0           # walking where it's told stays the main job
        R.action_rate_l2.weight = -0.02               # smoother joints
        R.dof_acc_l2.weight = -2.5e-7


gym.register(id="Mac-Velocity-Clean", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:MacCleanEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:MacPPORunnerCfg",
                     "default_agent": "rsl_rl"})


def clock_phase(env):
    """each env's beat, 0..1, from its own episode clock"""
    return (env.episode_length_buf * env.step_dt * gait_clock.F_GAIT) % 1.0


def clock_obs(env):
    p = 2 * torch.pi * clock_phase(env)
    return torch.stack([torch.sin(p), torch.cos(p)], dim=1)


def clock_contact(env, sensor_cfg, command_name="base_velocity"):
    """feet on the ground when the beat says stance (first half of each leg's beat), up when it says swing.
    told to stand: all four down. feet in order FL RR FR RL like gait_clock.OFFSET"""
    c = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    leg = (clock_phase(env).unsqueeze(1) + torch.as_tensor(gait_clock.OFFSET, device=env.device)) % 1.0
    match = (c == (leg < 0.5)).float().mean(dim=1)
    v = env.command_manager.get_command(command_name)[:, :2].norm(dim=1)
    still = (v <= 0.1).float() * c.float().mean(dim=1)
    return match * clean_fade(env, command_name) + still


@configclass
class MacClockEnvCfg(MacCleanEnvCfg):
    """clean gait with a fixed beat: the policy sees the clock, rewarded for feet following it. 47 obs"""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.gait_clock = ObsTerm(func=clock_obs)
        feet = self.rewards.trot_sync.params["sensor_cfg"]
        self.rewards.trot_sync = None
        self.rewards.on_beat = RewTerm(func=clock_contact, weight=1.0, params={"sensor_cfg": feet})


gym.register(id="Mac-Velocity-Clock", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:MacClockEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:MacPPORunnerCfg",
                     "default_agent": "rsl_rl"})


FOOT_R = 0.02                      # foot sphere radius, mac.py
TOE = (0.0, 0.0, -mac.SHIN)        # foot centre in the shin frame. the shin body origin is the KNEE, not the foot


def foot_state(env, asset_cfg):
    """world pos + velocity of the foot points. clean v1-v3 measured slip at the knee, oops"""
    r = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    q = r.body_link_quat_w.torch[:, ids]
    off = math_utils.quat_apply(q, torch.tensor(TOE, device=env.device).expand(q.shape[:-1] + (3,)))
    pos = r.body_link_pos_w.torch[:, ids] + off
    vel = r.body_link_lin_vel_w.torch[:, ids] + torch.cross(r.body_link_ang_vel_w.torch[:, ids], off, dim=-1)
    return pos, vel


def foot_clearance(env, asset_cfg, target=0.10, std=0.05, tanh_mult=2.0):
    """Spot recipe: a foot moving sideways should be up at target height. exp kernel, 1 = perfect.
    height above the lowest foot (the one standing), not world z: rough tiles sit +-0.6 m apart, Spot's is flat only"""
    pos, vel = foot_state(env, asset_cfg)
    h = pos[..., 2] - pos[..., 2].min(dim=1, keepdim=True)[0]
    err = torch.square(h - target) * torch.tanh(tanh_mult * vel[..., :2].norm(dim=-1))
    return torch.exp(-err.sum(dim=1) / std)


def foot_slip(env, asset_cfg, sensor_cfg, threshold=1.0):
    """Spot recipe: foot speed while it's loaded on the ground, at the actual foot"""
    f = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    on = f.norm(dim=-1).max(dim=1)[0] > threshold
    _, vel = foot_state(env, asset_cfg)
    return (vel[..., :2].norm(dim=-1) * on).sum(dim=1)


def _stance(env, sensor_cfg, threshold=1.0):
    f = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    return f.norm(dim=-1).max(dim=1)[0] > threshold


def body_height_feet(env, asset_cfg, sensor_cfg):
    """(body height above the standing feet - stand height)^2. works on rough ground, no height scan needed.
    the spot run had no height term and crouched to 0.33 m (stand 0.41)"""
    pos, _ = foot_state(env, asset_cfg)
    on = _stance(env, sensor_cfg).float()
    sole = pos[..., 2] - FOOT_R
    ground = torch.where(on.sum(1) > 0, (sole * on).sum(1) / on.sum(1).clamp(min=1), sole.min(dim=1)[0])
    h = env.scene[asset_cfg.name].data.root_pos_w.torch[:, 2] - ground
    return torch.square(h - mac.hip_height())


def body_height_up(env, asset_cfg, sensor_cfg, std=0.05):
    """same height as body_height_feet but as a bounded reward, 1 at stand height. -150 l2 was invisible next to
    spot's +22 of positive weights (0.35 m only cost 0.5)"""
    return torch.exp(-body_height_feet(env, asset_cfg, sensor_cfg) / std**2)


HIP_X = torch.tensor([mac.HIP_X, -mac.HIP_X, mac.HIP_X, -mac.HIP_X])   # feet order FL RR FR RL


def feet_under_hips(env, asset_cfg, sensor_cfg):
    """standing feet should sit around their own hip, front-back. a trot sweeps evenly around it (~0),
    the spot run propped its rear feet 20-30 cm behind the hips and dragged them"""
    r = env.scene[asset_cfg.name].data
    pos, _ = foot_state(env, asset_cfg)
    q = r.root_quat_w.torch.unsqueeze(1).expand(-1, pos.shape[1], -1)
    rel = math_utils.quat_apply_inverse(q, pos - r.root_pos_w.torch.unsqueeze(1))
    dx = rel[..., 0] - HIP_X.to(env.device)
    return (torch.square(dx) * _stance(env, sensor_cfg)).sum(dim=1)


def move_gate(env, std=0.25):
    """1 when it actually goes the commanded speed, ~0 when it doesn't.
    without this the scratch run learned to trot on the spot: gait + clearance + air time paid more (13.1/step)
    than actually walking (12.1/step), so it tapped in place at 0.04 m/s with a 1.4 m/s command"""
    r = env.scene["robot"].data
    err = torch.sum(torch.square(env.command_manager.get_command("base_velocity")[:, :2] - r.root_lin_vel_b.torch[:, :2]), dim=1)
    return torch.exp(-err / std)


class MovingGait(spot_mdp.GaitReward):
    def __call__(self, env, gate_std, std, max_err, velocity_threshold, synced_feet_pair_names, asset_cfg, sensor_cfg):
        r = super().__call__(env, std, max_err, velocity_threshold, synced_feet_pair_names, asset_cfg, sensor_cfg)
        return r * move_gate(env, gate_std)


def moving_air_time(env, gate_std, mode_time, velocity_threshold, asset_cfg, sensor_cfg):
    return spot_mdp.air_time_reward(env, asset_cfg, sensor_cfg, mode_time, velocity_threshold) * move_gate(env, gate_std)


def moving_clearance(env, gate_std, asset_cfg, std=0.05):
    return foot_clearance(env, asset_cfg, std=std) * move_gate(env, gate_std)


@configclass
class MacSpotEnvCfg(MacRoughEnvCfg):
    """rough terrain with the Spot RL recipe (isaaclab contrib spot, BD/AI Institute): mostly positive rewards,
    gait timing for diagonal pairs, ~0.3 s steps, foot clearance, strong smoothness + calm body. 45 obs, no clock"""

    def __post_init__(self):
        super().__post_init__()
        names = ["FL_shin", "RR_shin", "FR_shin", "RL_shin"]
        feet = SceneEntityCfg("contact_forces", body_names=names, preserve_order=True)
        feet_body = SceneEntityCfg("robot", body_names=names, preserve_order=True)
        robot = SceneEntityCfg("robot")
        R = self.rewards
        GATE = 0.25   # gait terms only pay while it moves like it's told (see move_gate)
        # task: tracking, Spot weights
        R.track_lin_vel_xy_exp.weight = 5.0
        R.track_ang_vel_z_exp.weight = 5.0
        # gait: the shape of the walk
        R.feet_air_time = None
        R.air_time = RewTerm(func=moving_air_time, weight=5.0,
                             params={"gate_std": GATE, "mode_time": 0.3, "velocity_threshold": 0.5, "asset_cfg": robot, "sensor_cfg": feet})
        R.gait = RewTerm(func=MovingGait, weight=10.0,
                         params={"gate_std": GATE, "std": 0.1, "max_err": 0.2, "velocity_threshold": 0.5,
                                 "synced_feet_pair_names": (("FL_shin", "RR_shin"), ("FR_shin", "RL_shin")),
                                 "asset_cfg": robot, "sensor_cfg": feet})
        R.clearance = RewTerm(func=moving_clearance, weight=2.0, params={"gate_std": GATE, "asset_cfg": feet_body})   # 0.5 (Spot) left the back feet at 2 cm, 5.8 steps/s shuffle
        # manners
        R.action_rate_l2 = None
        R.smooth = RewTerm(func=spot_mdp.action_smoothness_penalty, weight=-1.0)
        R.air_var = RewTerm(func=spot_mdp.air_time_variance_penalty, weight=-1.0, params={"sensor_cfg": feet})
        R.lin_vel_z_l2 = None
        R.ang_vel_xy_l2 = None
        R.base_motion = RewTerm(func=spot_mdp.base_motion_penalty, weight=-2.0, params={"asset_cfg": robot})
        R.flat_orientation_l2 = None
        R.base_orient = RewTerm(func=spot_mdp.base_orientation_penalty, weight=-3.0, params={"asset_cfg": robot})
        R.slip = RewTerm(func=foot_slip, weight=-0.5, params={"asset_cfg": feet_body, "sensor_cfg": feet})
        R.joint_pos = RewTerm(func=spot_mdp.joint_position_penalty, weight=-0.7,
                              params={"stand_still_scale": 5.0, "velocity_threshold": 0.5, "asset_cfg": robot})
        R.no_salute = RewTerm(func=foot_held_up, weight=-2.0, params={"sensor_cfg": feet})
        # posture: walk tall, legs under the body (spot run 1 crouched + splayed its rear legs)
        R.height = RewTerm(func=body_height_feet, weight=-150.0, params={"asset_cfg": feet_body, "sensor_cfg": feet})
        R.under_hips = RewTerm(func=feet_under_hips, weight=-10.0, params={"asset_cfg": feet_body, "sensor_cfg": feet})
        # MAC_ABL=flat,nodr,posture10,no_<term>+<term>: short what-causes-it tests, comma separated. empty = the real task
        abl = os.environ.get("MAC_ABL", "").split(",")
        if "flat" in abl:
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
            self.curriculum.terrain_levels = None
        if "nodr" in abl:
            self.scene.robot = mac_asset.robot_cfg()
            for e in ("push_robot", "add_base_mass", "base_com", "base_external_force_torque"):
                setattr(self.events, e, None)
        for a in abl:   # no_gait+air_time drops those reward terms
            if a.startswith("no_"):
                for t in a[3:].split("+"):
                    setattr(R, t, None)
        if "kp80" in abl:   # gemini's test: are KP 400 / KD 10 so stiff it braces? isaac-only, mac.py untouched
            self.scene.robot.actuators["legs"].stiffness = 80.0
            self.scene.robot.actuators["legs"].damping = 2.0
        if "posture10" in abl:
            R.height.weight *= 10
            R.under_hips.weight *= 10
        # kept from before: torques, joint acc, joint limits, thigh contacts, -200 on a fall


@configclass
class MacSymPPORunnerCfg(MacPPORunnerCfg):
    """same PPO, every batch also learned mirrored left<->right"""
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True, data_augmentation_func=mac_symmetry.compute_symmetric_states),
    )


gym.register(id="Mac-Velocity-Spot", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:MacSpotEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:MacSymPPORunnerCfg",
                     "default_agent": "rsl_rl"})


@configclass
class MacSoftEnvCfg(MacRoughEnvCfg):
    """the rough recipe that walked tall (8700), with KP 80 / KD 2 like spot/anymal instead of 400/10.
    spot recipe on top of 400/10 crouched + braced the rear legs, KP 80 alone halved the falls"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators["legs"].stiffness = 80.0
        self.scene.robot.actuators["legs"].damping = 2.0


gym.register(id="Mac-Velocity-Soft", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:MacSoftEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:MacSymPPORunnerCfg",
                     "default_agent": "rsl_rl"})


@configclass
class MacNightEnvCfg(MacSpotEnvCfg):
    """spot recipe + gemini's 4 changes: KP 80, flat first, 0.2 s stance/swing, posture terms that actually count.
    300-iteration tests: KP 80 cut falls 58-75% -> 17%, every recipe still crouches that early"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators["legs"].stiffness = 80.0
        self.scene.robot.actuators["legs"].damping = 2.0
        # flat first like the run that ended up walking tall. rough comes after
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
        R = self.rewards
        R.air_time.params["mode_time"] = 0.2   # 0.3 s stance at 10 km/h = 0.83 m stroke, legs reach 0.57 m
        R.clearance.params["std"] = 0.008      # 0.05: a 5 cm lift kept 95% of the reward, 10 cm only 5% more
        R.height = RewTerm(func=body_height_up, weight=2.5, params=R.height.params)
        R.under_hips.weight = -35.0            # -10: a rear foot parked 17 cm back cost 0.3 out of +22


gym.register(id="Mac-Velocity-Night", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:MacNightEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:MacSymPPORunnerCfg",
                     "default_agent": "rsl_rl"})


@configclass
class MacNightRoughEnvCfg(MacNightEnvCfg):
    """night recipe on the rough terrain + curriculum again. night 21000: 0/160 falls flat, 32/60 on blocks"""

    def __post_init__(self):
        super().__post_init__()
        rough = MacSpotEnvCfg()   # spot cfg still has the rough generator and terrain curriculum, take them back
        self.scene.terrain.terrain_type = rough.scene.terrain.terrain_type
        self.scene.terrain.terrain_generator = rough.scene.terrain.terrain_generator
        self.curriculum.terrain_levels = rough.curriculum.terrain_levels


gym.register(id="Mac-Velocity-NightRough", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:MacNightRoughEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:MacSymPPORunnerCfg",
                     "default_agent": "rsl_rl"})
