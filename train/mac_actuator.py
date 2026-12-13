#mac_actuator.py  Mac's motor in Isaac Lab
# PD like mac.drive, then the same torque-speed squeeze: full torque at standstill, zero at W_MAX, only when pushing along its own motion. Plus 0-20 ms latency and a strength roll per env.
import torch
import warp as wp
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.utils import configclass


class MacMotor(DelayedPDActuator):
    """DelayedPDActuator with mac.drive's clip. strength gets re-rolled per env on reset.
    strength scales the curve but the real cap always wins, so +10% never gives torque the motor doesn't have"""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.strength = torch.ones(self._num_envs, 1, device=self._device)

    def reset(self, env_ids=None, env_mask=None):
        super().reset(env_ids, env_mask)
        lo, hi = self.cfg.strength_range
        roll = torch.empty(self._num_envs, 1, device=self._device).uniform_(lo, hi)
        if env_mask is not None:
            self.strength = torch.where(wp.to_torch(env_mask).view(-1, 1).bool(), roll, self.strength)
        else:
            idx = slice(None) if env_ids is None else env_ids
            self.strength[idx] = roll[idx]

    def _clip_effort(self, effort, joint_vel):
        # mac.drive: lim = TAU_MAX * clip(1 - |w| / W_MAX, 0, 1) where tau * w > 0, else TAU_MAX
        cap = self.actuator_effort_limit
        line = cap * torch.clamp(1 - joint_vel.abs() / self.actuator_velocity_limit, 0, 1)
        lim = torch.where(effort * joint_vel > 0, line, cap)
        lim = torch.minimum(lim * self.strength, lim)     # weaker motor yes, stronger than the real one no
        self.applied_effort = torch.clamp(effort, -lim, lim)
        return self.applied_effort


@configclass
class MacMotorCfg(DelayedPDActuatorCfg):
    class_type: type = MacMotor
    strength_range: tuple[float, float] = (0.9, 1.1)   # motor strength DR, the top half gets eaten by the cap
