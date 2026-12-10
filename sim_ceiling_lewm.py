"""Simulator-as-model ceiling under LeWM's rules (plan 25, execute 25, replan; budget 50) on LeWM's 50 episodes.
COST=l2 (flat L2 on normalized agent+block pose) | succ (mirrors env success test: |dpos4|/20, dangle/(pi/9));
MIN=1 scores a plan by its best step instead of its last. usage: OFF=i N=1 COST=succ MIN=1 python sim_ceiling_lewm.py   (one process per episode; set OMP_NUM_THREADS=1)"""
import os, sys, time
import numpy as np
LP = os.environ.get("PUSHT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_pusht")); sys.path.insert(0, LP)
from stable_worldmodel.envs.pusht.env import PushT
d, NS, IT, NE, BUD = 25, 300, 30, 30, 50
Z = np.load(os.path.join(LP, "pusht_state.npz")); S_all, A_all, EP, ST, EPLEN = Z["state"], Z["action"], Z["ep"], Z["st"], Z["ep_len"]
A_STD = A_all.std(0); COST = os.environ.get("COST", "l2"); MIN = int(os.environ.get("MIN", 0))
OFF, N = int(os.environ.get("OFF", 0)), int(os.environ.get("N", 1))
MU = np.array([256., 256, 256, 256, 0, 0]); SD = np.array([100., 100, 100, 100, .7, .7])
feat = lambda s: (np.array([s[0], s[1], s[2], s[3], np.cos(s[4]), np.sin(s[4])]) - MU) / SD
def angd(a, b): x = np.abs(a - b) % (2 * np.pi); return min(x, 2 * np.pi - x)
def cost_of(s, goal, fg):
    if COST == "l2": return ((feat(s) - fg) ** 2).sum()
    return (np.linalg.norm(s[:4] - goal[:4]) / 20) ** 2 + (angd(s[4], goal[4]) / (np.pi / 9)) ** 2
valid = np.nonzero(ST <= EPLEN[EP] - d - 1)[0]; g = np.random.default_rng(42)
rows = np.sort(valid[g.choice(len(valid) - 1, size=50, replace=False)])[OFF:OFF + N]
sim = PushT(); sim.reset(seed=0); rng = np.random.default_rng(OFF)
def plan(cur, goal):
    fg = feat(goal); mu, sd = np.zeros((d, 2)), np.ones((d, 2))
    for it in range(IT):
        A = np.clip(mu + sd * rng.standard_normal((NS, d, 2)), -3, 3); A[0] = mu; c = np.empty(NS)
        for j in range(NS):
            sim._set_state(cur); best = np.inf
            for t, a_ in enumerate(A[j] * A_STD):
                sim.step(a_)
                if MIN or t == d - 1: best = min(best, cost_of(sim._get_obs(), goal, fg))
            c[j] = best
        el = A[np.argsort(c)[:NE]]; mu, sd = el.mean(0), el.std(0) + 0.02
    return mu
for r in rows:
    goal = S_all[r + d].astype(np.float64); cur = S_all[r].astype(np.float64)
    e = PushT(); e.reset(seed=0); e._set_state(cur); e._set_goal_state(goal); s_, steps = False, 0
    while steps < BUD and not s_:
        mu = plan(cur, goal)
        for a in mu * A_STD:
            e.step(a.astype(np.float64)); steps += 1
            if e.eval_state(goal, e._get_obs())[0]: s_ = True; break
        cur = np.asarray(e._get_obs(), np.float64)
    print("EP", r, int(s_), flush=True)
