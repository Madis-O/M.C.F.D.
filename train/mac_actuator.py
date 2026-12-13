#mac_actuator.py  Mac's motor in Isaac Lab
# PD like mac.drive, then the same back-EMF limit: full torque at standstill, pushing torque gone at W_MAX, forced braking past it. Plus 0-20 ms latency and a strength roll per env.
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
        # same as mac.drive: voltage limit with back-EMF. past no-load speed the upper bound goes negative = forced braking
        cap = self.actuator_effort_limit * self.strength.clamp(max=1.0)   # weaker motor yes, stronger than the real one no
        r = joint_vel / self.actuator_velocity_limit
        hi = torch.clamp(cap * (1 - r), -cap, cap)
        lo = torch.clamp(cap * (-1 - r), -cap, cap)
        self.applied_effort = torch.clamp(effort, lo, hi)
        return self.applied_effort


@configclass
class MacMotorCfg(DelayedPDActuatorCfg):
    class_type: type = MacMotor
    strength_range: tuple[float, float] = (0.9, 1.1)   # motor strength DR, the top half gets eaten by the cap
