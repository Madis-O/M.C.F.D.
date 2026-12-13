#widen_ckpt.py  Grow a checkpoint's input for new observations
# Pads the first layer of actor + critic (and Adam's memory of it) with zero columns. Same behaviour as before, it learns to use the new inputs.
# usage: python widen_ckpt.py <in.pt> <out.pt> <n_new>
import sys
import torch

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ck = torch.load(src, map_location="cpu", weights_only=False)
old = ck["actor_state_dict"]["mlp.0.weight"].shape[1]


def pad(w):
    return torch.cat([w, torch.zeros(w.shape[0], n, dtype=w.dtype)], dim=1)


for net in ("actor_state_dict", "critic_state_dict"):
    ck[net]["mlp.0.weight"] = pad(ck[net]["mlp.0.weight"])
hit = 0
for st in ck["optimizer_state_dict"]["state"].values():
    for key in ("exp_avg", "exp_avg_sq"):
        if key in st and st[key].dim() == 2 and st[key].shape[1] == old:
            st[key] = pad(st[key])
            hit += 1
if hit != 4:
    raise SystemExit(f"expected 4 Adam tensors on the input layers, padded {hit}. checkpoint layout changed?")
torch.save(ck, dst)
print(f"{src} -> {dst}: input {old} -> {old + n}")
