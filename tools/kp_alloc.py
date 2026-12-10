# which object does each keypoint track? R2 of each kp (x,y) vs agent xy and block xy (linear), on held-out frames
import sys, os, glob, numpy as np, torch
sys.argv = ["jepa_pusht.py", "kp_eqvrec", "0", "0"]; os.environ["EVAL_N"] = "0"
src = open("jepa_pusht.py").read().split("gtr = np.random.default_rng(SEED + 1)")[0]
exec(compile(src, "j48", "exec"))
for f in sorted(glob.glob("ckpts/*_kp_*.pt")):
    name = os.path.basename(f)[:-3]; base = name.split("_kp")[0]
    M = base; KPENC = True
    e = KPEnc().to(dev); e.load_state_dict(torch.load(f, map_location=dev)["enc"]); e.eval()
    r = torch.as_tensor(np.random.default_rng(9).choice(HO, 4096, replace=False), device=dev)
    with torch.no_grad(): z = torch.cat([e(obs(S_t[r[i:i+1024]])) for i in range(0, 4096, 1024)]).cpu().numpy()
    s = S_t[r].cpu().numpy(); nk = z.shape[1] // 2
    def r2(Y, X):
        X = np.c_[X, np.ones(len(X))]; W = np.linalg.lstsq(X, Y, rcond=None)[0]; return 1 - ((X @ W - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    lab = []; var = []
    for k in range(nk):
        kp = np.c_[z[:, k], z[:, nk + k]]; var.append(kp.var(0).sum())
        a, b = r2(kp, s[:, :2]), r2(kp, s[:, 2:4]); lab.append("A" if a > b + .1 else ("B" if b > a + .1 else "?"))
    var = np.array(var); lab = np.array(lab)
    print(f"{name:22s} agent {sum(lab=='A'):2d} block {sum(lab=='B'):2d} other {sum(lab=='?'):2d} | var share agent {var[lab=='A'].sum()/var.sum():.2f} block {var[lab=='B'].sum()/var.sum():.2f}")
