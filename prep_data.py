"""Build local_pusht/pusht_state.npz from the LeWM PushT expert dataset (pusht_expert_train.h5).

Download: https://huggingface.co/collections/quentinll/lewm  (see the LeWM README for decompression)
usage:   python prep_data.py /path/to/pusht_expert_train.h5

Output arrays (rows sorted by episode, then step, so row+k is k steps later in the same episode):
  state  [N, 7]  float32  agent x, y, block x, y, block angle, (agent velocity x, y)
  action [N, 2]  float32
  ep     [N]     int      episode index (0..E-1)
  st     [N]     int      step index within the episode
  ep_len [E]     int      episode lengths
Only state[:, :5] is used.
"""
import sys, os, numpy as np, h5py

src = sys.argv[1]
with h5py.File(src, "r") as f:
    keys = list(f.keys()); print("keys:", keys)
    epk = "episode_idx" if "episode_idx" in f else "ep_idx"
    state = np.asarray(f["state"], np.float32); action = np.asarray(f["action"], np.float32)
    ep = np.asarray(f[epk]).astype(np.int64); st = np.asarray(f["step_idx"]).astype(np.int64)
o = np.lexsort((st, ep)); state, action, ep, st = state[o], action[o], ep[o], st[o]
_, ep = np.unique(ep, return_inverse=True)                       # relabel 0..E-1
ep_len = np.bincount(ep)
ok = np.isfinite(action).all(1) & np.isfinite(state).all(1)
print(f"rows {len(ep)}  episodes {len(ep_len)}  state {state.shape}  non-finite rows {(~ok).sum()}")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_pusht", "pusht_state.npz")
np.savez(out, state=state, action=np.nan_to_num(action), ep=ep, st=st, ep_len=ep_len); print("wrote", out)
