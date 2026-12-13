#mac_symmetry.py  Left-right mirror for PPO data augmentation
# Every sample also gets learned mirrored left<->right, so the policy can't favour one side (RL sat 31 cm back, RR 19).
# Left-right only: Mac's knees all point back, so a front-back flip of Mac isn't Mac (ANYmal's 4-way trick doesn't apply).
import torch

# obs layout (45): ang vel 3, gravity 3, cmd vx vy wz 3, joint pos 12, joint vel 12, last action 12
_BASE_SIGN = (-1, 1, -1,   1, -1, 1,   1, -1, -1)   # mirror in the xz plane: wx, wz, gy, vy, yaw rate flip


def _mirror_name(n):
    """FL_ab -> FR_ab, RL_knee -> RR_knee. second letter is the side, first is front/rear"""
    leg, j = n.split("_", 1)
    return leg[0] + {"L": "R", "R": "L"}[leg[1]] + "_" + j


def _joint_perm_sign(names, device):
    perm = [names.index(_mirror_name(n)) for n in names]
    sign = [-1.0 if n.endswith("_ab") else 1.0 for n in names]   # ab rolls the other way on the other side
    return torch.tensor(perm, device=device), torch.tensor(sign, device=device)


@torch.no_grad()
def compute_symmetric_states(env, obs=None, actions=None):
    names = list(env.unwrapped.scene["robot"].joint_names)
    obs_aug = act_aug = None
    if obs is not None:
        p = obs["policy"]
        if p.shape[1] != 45:
            raise RuntimeError(f"mac_symmetry knows the 45-obs layout, got {p.shape[1]}")
        perm, sign = _joint_perm_sign(names, p.device)
        m = torch.empty_like(p)
        m[:, :9] = p[:, :9] * torch.tensor(_BASE_SIGN, device=p.device)
        for s in (9, 21, 33):
            m[:, s:s + 12] = p[:, s:s + 12][:, perm] * sign
        obs_aug = obs.repeat(2)
        obs_aug["policy"][p.shape[0]:] = m
    if actions is not None:
        perm, sign = _joint_perm_sign(names, actions.device)
        act_aug = torch.cat([actions, actions[:, perm] * sign], dim=0)
    return obs_aug, act_aug
