"""Encode held-out frames with a trained checkpoint and save latents + states for a 3D PCA plot.
usage: KP_LOGT=0 python tools/pca_latents.py checkpoints/eqvrec_kp_sig03inv_s0.pt out.npz"""
import sys, os, numpy as np, torch
ck, out = sys.argv[1], sys.argv[2]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.argv = [os.path.join(root, "jepa_pusht.py"), "kp_eqvrec", "0", "0"]; os.environ.setdefault("KP_LOGT", "0")
__file__ = sys.argv[0]
src = open(sys.argv[0]).read().split("gtr = np.random.default_rng(SEED + 1)")[0]
exec(compile(src, "jepa_pusht", "exec"))
st = torch.load(ck, map_location=dev); enc.load_state_dict(st["enc"]); enc.eval()
g = np.random.default_rng(0)
r = np.sort(g.choice(HO, 6000, replace=False))
held_eps = np.unique(EP[HO]); trj = []
for e in g.choice(held_eps, 8, replace=False):
    rows = np.nonzero(EP == e)[0]; trj.append(rows)
def encode(rows):
    with torch.no_grad():
        return torch.cat([enc(obs(S_t[torch.as_tensor(rows[i:i + 1024], device=dev)])) for i in range(0, len(rows), 1024)]).cpu().numpy()
Z = encode(r); T = [encode(t) for t in trj]
np.savez(out, Z=Z, S=S_all[r, :5], T=np.array(T, dtype=object), TS=np.array([S_all[t, :5] for t in trj], dtype=object))
print("saved", Z.shape, [len(t) for t in trj])
