"""Real-simulator ceiling for the same protocol: frameskip 1, OPEN-LOOP (plan once, execute all), flat-L2 terminal cost, with the TRUE simulator as the model.
usage: python sim_ceiling.py N d NS IT [EXEC]   EXEC=budget steps to execute (default d); success = any step meets env rule"""
import os, sys, time
import numpy as np
LP = os.environ.get("PUSHT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_pusht")); sys.path.insert(0, LP)
from stable_worldmodel.envs.pusht.env import PushT
N, d, NS, IT = map(int, sys.argv[1:5]); NE = max(10, NS // 10)
Z = np.load(os.path.join(LP, "pusht_state.npz"))
S_all, A_all, EP, ST, EPLEN = Z["state"], Z["action"], Z["ep"], Z["st"], Z["ep_len"]
A_STD = A_all.std(0)
g = np.random.default_rng(123); n_ep = len(EPLEN); held = np.zeros(n_ep, bool); held[g.choice(n_ep, n_ep // 10, replace=False)] = True
ln = EPLEN[EP]; valid = (ST >= 5) & (ST + 5 < ln); HO = np.nonzero(valid & held[EP])[0]
MU = np.array([256., 256, 256, 256, 0, 0]); SD = np.array([100., 100, 100, 100, .7, .7])
feat = lambda s: (np.array([s[0], s[1], s[2], s[3], np.cos(s[4]), np.sin(s[4])]) - MU) / SD
ge = np.random.default_rng(1000); cand = HO[(ST[HO] + d < EPLEN[EP[HO]])]
OFF = int(os.environ.get('OFF', 0)); rows = np.sort(cand[ge.choice(len(cand), 100, replace=False)])[OFF:OFF + N]
sim = PushT(); sim.reset(seed=0); rng = np.random.default_rng(0); ok = []; t = time.time()
for r in rows:
    goal = S_all[r + d].astype(np.float64); fg = feat(goal); cur = S_all[r].copy()
    mu, sd = np.zeros((d, 2)), np.ones((d, 2))
    for it in range(IT):
        A = np.clip(mu + sd * rng.standard_normal((NS, d, 2)), -3, 3); A[0] = mu; c = np.empty(NS)
        for j in range(NS):
            sim._set_state(cur)
            for a in A[j] * A_STD: sim.step(a)
            c[j] = ((feat(sim._get_obs()) - fg) ** 2).sum()
        el = A[np.argsort(c)[:NE]]; mu, sd = el.mean(0), el.std(0) + 0.02
    e = PushT(); e.reset(seed=0); e._set_state(cur); e._set_goal_state(goal); s_ = False
    for a in mu * A_STD:
        e.step(a.astype(np.float64))
        if e.eval_state(goal, e._get_obs())[0]: s_ = True; break
    ok.append(s_); print('EP', r, int(s_), flush=True)
print(f"SIMOPEN N={N} d={d} NS={NS} IT={IT} succ={100*np.mean(ok):.0f} {time.time()-t:.0f}s", flush=True)
