"""PushT JEPA world model at 48x48 grayscale, frameskip 1: multi-step rollout loss, open-loop flat-L2 CEM planning.

usage: python jepa_pusht.py METHOD [STEPS=15000] [SEED=0]

METHOD (pixel CNN encoder):  oracle (true state, learned predictor) | sg | ema | recon | sigreg | vicreg | svreg
                              | emasig (EMA warmup -> SIGReg) | ln | emaln | emaln_spec | sigproj
prefix kp_ -> soft-argmax keypoint encoder, e.g. kp_sigreg, kp_kvar, kp_eqv, kp_eqvrec
Best recipe:  KP_LOGT=0 ADD_SIG=0.03 INV=1 python jepa_pusht.py kp_eqvrec 15000 0

env vars
  model/loss : K (rollout length, 16)  D (latent dim, 32)  LAM (0.1)  KP_LOGT (1.0; 0 for the recipe)  KP_SCALE (3.0)
               LAM_REC (1.0, keypoint->frame reconstruction weight for eqvrec)  ADD_SIG (extra SIGReg weight)
               INV (inverse-dynamics weight)  NPRED / PRED_H (predictor heads / width)  AC_W  EMAW
  planning   : EVAL_N (episodes, 50)  d (goal offset, 25)  CEM_NS (300)  CEM_IT (30)  CEM_NE (30)  CEM_SEED
               LOAD=ckpt.pt (skip training, evaluate a checkpoint)  ENS=a.pt,b.pt (sum of median-normalised costs)
               DUMP=file.json (per-episode success)
  real frames: PIX=1 (train/plan on the dataset's own frames instead of renders from state; needs px{RES}.npy from prep_frames.py)
               RESPX (48 or 64)  PXGRAY=1 (grayscale)  BGSUB=1 (subtract the static background: median of 20k frames)
               Real-frame recipe: PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 KP_LOGT=0 ADD_SIG=0.03 INV=1 python jepa_pusht.py kp_eqvrec 15000 0
  data       : PUSHT_DIR (folder with pusht_state.npz, px48.npy / px64.npy and the stable_worldmodel PushT env; default ./local_pusht)
"""
import os, sys, json, time, copy
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
LP = os.environ.get("PUSHT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_pusht")); sys.path.insert(0, LP)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
M = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 15000; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
K = int(os.environ.get("K", 16)); D = int(os.environ.get("D", 32)); LAM = float(os.environ.get("LAM", 0.1))
EVAL_N = int(os.environ.get("EVAL_N", 50)); DG = int(os.environ.get("d", 25)); TAG = os.environ.get("TAG", "")
PIX = int(os.environ.get("PIX", 0)); GRAY = int(os.environ.get("PXGRAY", 0))
BS, LR, RES = 128, 1e-3, (int(os.environ.get("RESPX", 48)) if PIX else 48)
CH = 3 if (PIX and not GRAY) else 1
KPENC = M.startswith("kp_")
if KPENC: M = M[3:]; TAG = "_kp" + TAG
if M == "oracle": D = 6
torch.manual_seed(SEED); np.random.seed(SEED)

Z = np.load(os.path.join(LP, "pusht_state.npz"))
S_all, A_all, EP, ST, EPLEN = Z["state"], Z["action"], Z["ep"], Z["st"], Z["ep_len"]
A_STD = A_all.std(0)
g = np.random.default_rng(123); n_ep = len(EPLEN); held = np.zeros(n_ep, bool); held[g.choice(n_ep, n_ep // 10, replace=False)] = True
ln = EPLEN[EP]
TR = np.nonzero((ST >= 1) & (ST + K < ln) & ~held[EP])[0]
HO = np.nonzero((ST >= 5) & (ST + 5 < ln) & held[EP])[0]          # same eval pool as sim_open.py
S_t = torch.tensor(S_all[:, :5], device=dev); A_t = torch.tensor(A_all / A_STD, device=dev, dtype=torch.float32)

SS = 2; G = RES * SS
_c = (torch.arange(G, device=dev, dtype=torch.float32) + 0.5) * 512 / G
PY_, PX_ = torch.meshgrid(_c, _c, indexing="ij")
LUM = lambda rgb: 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
C_TEE, C_AG = LUM([119 / 255, 136 / 255, 153 / 255]), LUM([65 / 255, 105 / 255, 225 / 255])


def render(s):                                        # [B,5] -> [B,1,48,48] gray in [-1,1]
    ax, ay, bx, by, th = [s[:, i, None, None] for i in range(5)]
    dx, dy = PX_ - bx, PY_ - by; c, sn = torch.cos(th), torch.sin(th)
    lx, ly = c * dx + sn * dy, -sn * dx + c * dy
    tee = ((lx.abs() <= 60) & (ly >= 0) & (ly <= 30)) | ((lx.abs() <= 15) & (ly >= 30) & (ly <= 120))
    ag = (PX_ - ax) ** 2 + (PY_ - ay) ** 2 <= 15 ** 2
    img = torch.ones(len(s), G, G, device=dev)
    img = torch.where(ag, torch.full_like(img, C_AG), img); img = torch.where(tee, torch.full_like(img, C_TEE), img)
    return F.avg_pool2d(img[:, None], SS) * 2 - 1


MU = torch.tensor([256., 256, 256, 256, 0, 0], device=dev); SD = torch.tensor([100., 100, 100, 100, .7, .7], device=dev)


if PIX:
    PXS = np.load(os.path.join(LP, f"px{RES}.npy"), mmap_mode="r")   # [N,RES,RES,3] uint8 real dataset frames, memory-mapped (shared page cache)


BGSUB = int(os.environ.get("BGSUB", 0))
if PIX and BGSUB:                                      # static background (board, border, goal T) = per-pixel median over random frames
    _bgf = os.path.join(os.path.dirname(PXS.filename), f"bg{RES}.npy")
    if os.path.exists(_bgf): _bg = np.load(_bgf)
    else:                                              # row-by-row reads: fancy-indexing a large memmap can be very slow
        _ix = np.sort(np.random.default_rng(7).choice(len(PXS), 20000, replace=False))
        _bg = np.median(np.stack([np.asarray(PXS[i]) for i in _ix]).astype(np.float32), 0); np.save(_bgf, _bg)
    BG = torch.from_numpy(_bg).to(dev).permute(2, 0, 1)[None] / 127.5 - 1
    if GRAY: BG = BG.mean(1, keepdim=True)


def obsr(r):                                           # rows -> observations (real frames if PIX, else rendered from state)
    if PIX and M != "oracle":
        x = torch.from_numpy(PXS[r.cpu().numpy()]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        x = x.mean(1, keepdim=True) if GRAY else x
        return x - BG if BGSUB else x
    return obs(S_t[r])


def shift_img(x, p):                                   # translate images by p pixels [B,2] (x,y); uncovered area = white background
    th = torch.zeros(len(x), 2, 3, device=dev); th[:, 0, 0] = 1; th[:, 1, 1] = 1; th[:, :, 2] = -2 * p / RES
    g = F.affine_grid(th, list(x.shape), align_corners=False)
    if BGSUB: return F.grid_sample(x, g, align_corners=False, padding_mode="zeros")   # background removed: only objects move, fill 0
    return F.grid_sample(x - 1, g, align_corners=False, padding_mode="zeros") + 1


def obs(s):
    if M == "oracle":
        return (torch.stack([s[:, 0], s[:, 1], s[:, 2], s[:, 3], torch.cos(s[:, 4]), torch.sin(s[:, 4])], 1) - MU) / SD
    return render(s)


class Enc(nn.Module):
    def __init__(s):
        super().__init__(); ch = [CH, 32, 64, 64, 64]; L = []
        for i in range(4): L += [nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1), nn.GroupNorm(8, ch[i + 1]), nn.GELU()]
        s.conv = nn.Sequential(*L); s.fc = nn.Linear(64 * (RES // 16) ** 2, D); s.ln = nn.LayerNorm(D, elementwise_affine=False) if M in ("ln", "emaln", "emaln_spec") else nn.Identity()
    def forward(s, x): return x if M == "oracle" else s.ln(s.fc(s.conv(x).flatten(1)))


class KPEnc(nn.Module):                               # soft-argmax keypoints: latent = D/2 (x,y) coords in [-1,1]
    def __init__(s):
        super().__init__(); nk = D // 2
        s.conv = nn.Sequential(nn.Conv2d(CH, 32, 4, 2, 1), nn.GroupNorm(8, 32), nn.GELU(),
                               nn.Conv2d(32, 64, 3, 1, 1), nn.GroupNorm(8, 64), nn.GELU(),
                               nn.Conv2d(64, 64, 3, 1, 1), nn.GroupNorm(8, 64), nn.GELU(),
                               nn.Conv2d(64, 64, 3, 1, 1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, nk, 1))
        s.logt = nn.Parameter(torch.tensor(float(os.environ.get("KP_LOGT", 1.0))))
        g = torch.linspace(-1, 1, RES // 2); s.register_buffer("gx", g[None, :].expand(RES // 2, -1).reshape(-1)); s.register_buffer("gy", g[:, None].expand(-1, RES // 2).reshape(-1))
    def forward(s, x):
        h = s.conv(x).flatten(2) * s.logt.exp(); p = h.softmax(-1)
        return torch.cat([(p * s.gx).sum(-1), (p * s.gy).sum(-1)], -1) * float(os.environ.get("KP_SCALE", 3.0))


class BlobDec(nn.Module):                             # keypoints -> Gaussian blobs (24x24) -> 48x48 frame; geometry only
    def __init__(s):
        super().__init__(); nk = D // 2; h = RES // 2
        g = torch.linspace(-1, 1, h); s.register_buffer("gx", g[None, :].expand(h, -1)); s.register_buffer("gy", g[:, None].expand(-1, h))
        s.net = nn.Sequential(nn.Conv2d(nk, 64, 3, 1, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 1, 1), nn.GELU(), nn.Upsample(scale_factor=2),
                              nn.Conv2d(64, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, CH, 3, 1, 1))
    def forward(s, z):
        nk = D // 2; c = z / float(os.environ.get("KP_SCALE", 3.0)); x, y = c[:, :nk, None, None], c[:, nk:, None, None]
        m = torch.exp(-((s.gx - x) ** 2 + (s.gy - y) ** 2) / (2 * 0.08 ** 2))
        return s.net(m)


class Pred(nn.Module):                                # [z_{t-1}, z_t, a_t] -> z_{t+1} (residual)
    def __init__(s, h=384):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(2 * D + 2, h), nn.GELU(), nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, D))
    def forward(s, z0, z1, a): return z1 + s.net(torch.cat([z0, z1, a], -1))


class Dec(nn.Module):
    def __init__(s):
        super().__init__(); s.fc = nn.Linear(D, 64 * 3 * 3); L = []; ch = [64, 64, 64, 32]
        for i in range(3): L += [nn.ConvTranspose2d(ch[i], ch[i + 1], 4, 2, 1), nn.GELU()]
        L += [nn.ConvTranspose2d(32, 1, 4, 2, 1)]; s.net = nn.Sequential(*L)
    def forward(s, z): return s.net(s.fc(z).view(-1, 64, 3, 3))


def sigreg(z, Mp=256, knots=17):
    P = F.normalize(torch.randn(z.shape[1], Mp, device=z.device), dim=0); x = z @ P
    t = torch.linspace(0, 3, knots, device=z.device); xt = x[:, :, None] * t
    phi = torch.exp(-t ** 2 / 2); err = ((torch.cos(xt).mean(0) - phi) ** 2 + torch.sin(xt).mean(0) ** 2) * phi
    return torch.trapz(err, t, dim=-1).mean() * z.shape[0]


def vicreg(z):
    std = torch.sqrt(z.var(0) + 1e-4); v = F.relu(1 - std).mean()
    zc = z - z.mean(0); C = zc.T @ zc / (len(z) - 1); off = C - torch.diag(torch.diag(C))
    return 25 * v + (off ** 2).sum() / z.shape[1]


def svreg(z):                                         # push normalized singular values toward uniform (spectral flatness)
    s = torch.linalg.svdvals((z - z.mean(0)).cpu()).to(z.device); p = s / s.sum()
    return -(p * (p + 1e-8).log()).sum() * -1 + np.log(z.shape[1])


NPRED = int(os.environ.get("NPRED", 1)); PH = int(os.environ.get("PRED_H", 384))
enc = (KPEnc() if KPENC else Enc()).to(dev); preds = nn.ModuleList([Pred(PH) for _ in range(NPRED)]).to(dev); pred = preds[0]
dec = Dec().to(dev) if M == "recon" else (BlobDec().to(dev) if M == "eqvrec" else None)
ADD_SIG = float(os.environ.get("ADD_SIG", 0)); INV = float(os.environ.get("INV", 0))
inv = nn.Sequential(nn.Linear(2 * D, 256), nn.GELU(), nn.Linear(256, 2)).to(dev) if INV > 0 else None
proj = nn.Sequential(nn.Linear(D, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Linear(128, 128)).to(dev) if M == "sigproj" else None
_k = torch.arange(K, dtype=torch.float32)                                   # orthonormal DCT-II over the K rollout steps
UDCT = torch.cos(np.pi / K * (_k[None] + 0.5) * _k[:, None]) * torch.sqrt(torch.tensor(2.0 / K)); UDCT[0] /= np.sqrt(2.0); UDCT = UDCT.to(dev)
WDCT = torch.tensor([1.0] + [float(os.environ.get("AC_W", 2.0))] * (K - 1), device=dev)   # E2EWAM AC:DC = 2:1
params = list(preds.parameters()) + ([] if M == "oracle" else list(enc.parameters())) + (list(dec.parameters()) if dec else []) + (list(proj.parameters()) if proj else []) + (list(inv.parameters()) if inv is not None else [])
opt = torch.optim.AdamW(params, LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS + 1, pct_start=0.05)
tgt = copy.deepcopy(enc).requires_grad_(False) if M in ("ema", "emasig", "emaln", "emaln_spec") else None
EMAW = int(os.environ.get("EMAW", 1000))
LOAD = os.environ.get("LOAD", "")
if LOAD:
    _ck = torch.load(LOAD, map_location=dev); enc.load_state_dict(_ck["enc"]); (preds.load_state_dict(_ck["preds"]) if "preds" in _ck else pred.load_state_dict(_ck["pred"])); STEPS = 0
n_model = sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in preds.parameters())
print("params enc+pred", n_model, "enc", sum(p.numel() for p in enc.parameters()), flush=True)


def rollout_r2(n=512, T=32):
    """open-loop: predicted vs encoded latent over T steps; R2 = 1 - mse/var(z)."""
    pool = HO[(ST[HO] + T < EPLEN[EP[HO]])]; r = torch.as_tensor(np.random.default_rng(5).choice(pool, n, replace=False), device=dev)
    with torch.no_grad():
        zs = torch.stack([enc(obsr(r + k - 1)) for k in range(T + 2)]); var = zs.reshape(-1, zs.shape[-1]).var(0).sum()
        za, zb = zs[0], zs[1]; out = []
        for k in range(T):
            za, zb = zb, pred(za, zb, A_t[r + k]); out.append(float(1 - ((zb - zs[k + 2]) ** 2).sum(-1).mean() / var))
    return out


gtr = np.random.default_rng(SEED + 1); t0 = time.time(); log = []
for step in range(0 if LOAD else STEPS + 1):
    rows = torch.as_tensor(TR[gtr.integers(0, len(TR), BS)], device=dev)
    ss = torch.stack([S_t[rows + k - 1] for k in range(K + 2)])             # s_{t-1..t+K}
    aa = torch.stack([A_t[rows + k] for k in range(K)])
    x = obsr(torch.stack([rows + k - 1 for k in range(K + 2)]).reshape(-1)); z = enc(x).view(K + 2, BS, -1)
    use_ema = M in ("ema", "emaln", "emaln_spec") or (M == "emasig" and step < EMAW)
    if use_ema:
        with torch.no_grad(): zt = tgt(x).view(K + 2, BS, -1)
    elif M == "sg": zt = z.detach()
    else: zt = z
    lp = 0
    for q_ in preds:
        za, zb, P = z[0], z[1], []
        for k in range(K):
            za, zb = zb, q_(za, zb, aa[k]); P.append(zb)
        E = torch.stack(P) - zt[2:]                                          # [K,B,D] rollout errors
        if M == "emaln_spec": lp = lp + (WDCT[:, None, None] * torch.einsum("kj,jbd->kbd", UDCT, E) ** 2).sum(0).mean() / WDCT.mean() / K / NPRED
        else: lp = lp + (E ** 2).mean() / NPRED
    zf = z[1]; reg = torch.zeros((), device=dev)
    if M == "sigreg" or (M == "emasig" and step >= EMAW): reg = LAM * sigreg(zf)
    elif M == "sigproj": reg = LAM * sigreg(proj(zf))
    elif M == "vicreg": reg = vicreg(zf)
    elif M == "svreg": reg = svreg(zf)
    elif M in ("eqv", "eqvrec"):                                   # shift-equivariance: translate scene by (dx,dy) world units,
        sh = (torch.rand(BS, 2, device=dev) * 2 - 1) * 60    # every keypoint must move by the matching soft-argmax amount
        k = 2.0 / (RES // 2 - 1) / (512 / (RES // 2)) * float(os.environ.get("KP_SCALE", 3.0))
        if PIX: zsh = enc(shift_img(x.view(K + 2, BS, CH, RES, RES)[1], sh * RES / 512))   # whole-frame shift (background moves too)
        else: s1 = ss[1].clone(); s1[:, 0:2] += sh; s1[:, 2:4] += sh; zsh = enc(obs(s1))
        nk = D // 2
        exp = torch.cat([zf[:, :nk] + k * sh[:, :1], zf[:, nk:] + k * sh[:, 1:]], 1)
        reg = LAM * 10 * F.mse_loss(zsh, exp)
        if M == "eqvrec": reg = reg + float(os.environ.get("LAM_REC", 1.0)) * F.mse_loss(dec(zf), x.view(K + 2, BS, CH, RES, RES)[1])
    elif M == "kvar": reg = LAM * F.relu(1 - torch.sqrt(zf.var(0) + 1e-4)).mean()
    elif M == "recon": reg = F.mse_loss(dec(zf), x.view(K + 2, BS, CH, RES, RES)[1])
    if ADD_SIG > 0: reg = reg + ADD_SIG * sigreg(zf)
    if INV > 0: reg = reg + INV * F.mse_loss(inv(torch.cat([z[1:K + 1].reshape(-1, D), z[2:K + 2].reshape(-1, D)], 1)), aa.reshape(-1, 2))
    loss = lp + reg
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if KPENC and M == "eqvrec" and step % 500 == 0 and 1000 <= step < STEPS * 0.6:
        with torch.no_grad():
            nk = D // 2; xy = torch.stack([zf[:, :nk], zf[:, nk:]], -1)          # [B,nk,2]
            sd = xy.std(0).norm(dim=-1); kps = float(os.environ.get("KP_SCALE", 3.0))
            dead = sd < 0.1 * sd.max()
            dd = (xy[:, :, None] - xy[:, None]).norm(dim=-1).mean(0) + torch.eye(nk, device=dev) * 1e9
            dup = torch.zeros(nk, dtype=torch.bool, device=dev)
            for i, j in (dd < 0.1 * sd.max()).nonzero().tolist():
                if i < j and not dup[i]: dup[j] = True
            bad = (dead | dup).nonzero().flatten().tolist()
            last = enc.conv[-1]
            for k_ in bad:
                nn.init.normal_(last.weight[k_], std=0.05); last.bias[k_].zero_()
            if bad: print(json.dumps(dict(step=step, restarted=bad)), flush=True)
    if tgt is not None and use_ema:
        with torch.no_grad():
            for pt, pe in zip(tgt.parameters(), enc.parameters()): pt.lerp_(pe, 0.005)
    if step % 2500 == 0 or step == STEPS:
        rec = dict(step=step, lp=float(lp), reg=float(reg), zstd=float(zf.std(0).mean()), t=round(time.time() - t0))
        if step == STEPS or step % 5000 == 0: r2 = rollout_r2(); rec.update(r2_1=r2[0], r2_8=r2[7], r2_16=r2[15], r2_32=r2[31])
        log.append(rec); print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)

from stable_worldmodel.envs.pusht.env import PushT


@torch.no_grad()
def plan_eval(n=EVAL_N, d=DG, NS=300, NE=30, IT=30):
    enc.eval(); preds.eval()
    if os.environ.get("CEM_SEED"): torch.manual_seed(int(os.environ["CEM_SEED"]))
    ge = np.random.default_rng(1000); cand = HO[(ST[HO] + d < EPLEN[EP[HO]])]
    rows = np.sort(cand[ge.choice(len(cand), 100, replace=False)])[:n]
    r = torch.as_tensor(rows, device=dev)
    MS = [(enc, q_) for q_ in preds]
    for p_ in [x for x in os.environ.get("ENS", "").split(",") if x]:
        e_, q_ = copy.deepcopy(enc), copy.deepcopy(pred); ck_ = torch.load(p_, map_location=dev); e_.load_state_dict(ck_["enc"]); q_.load_state_dict(ck_["pred"]); e_.eval(); q_.eval(); MS.append((e_, q_))
    ZZ = [(e_(obsr(r + d)), e_(obsr(r - 1)), e_(obsr(r))) for e_, _ in MS]
    mu = torch.zeros(n, d, 2, device=dev); sd = torch.ones_like(mu)
    for it in range(IT):
        A = (mu[:, None] + sd[:, None] * torch.randn(n, NS, d, 2, device=dev)).clamp(-3, 3); A[:, 0] = mu
        Af = A.reshape(n * NS, d, 2); cost = 0
        for (e_, q_), (zg, z0, z1) in zip(MS, ZZ):
            za, zb = z0.repeat_interleave(NS, 0), z1.repeat_interleave(NS, 0)
            for h in range(d): za, zb = zb, q_(za, zb, Af[:, h])
            c_ = ((zb - zg.repeat_interleave(NS, 0)) ** 2).sum(-1).view(n, NS)
            cost = cost + c_ / (c_.median(1, keepdim=True).values + 1e-8) if len(MS) > 1 else c_
        el = A.gather(1, cost.topk(NE, largest=False).indices[:, :, None, None].expand(-1, -1, d, 2))
        mu, sd = el.mean(1), el.std(1) + 0.02
    act = mu.cpu().numpy() * A_STD; ok = []
    for i, row in enumerate(rows):
        e = PushT(); e.reset(seed=0); e._set_state(S_all[row]); goal = S_all[row + d].astype(np.float64); e._set_goal_state(goal); s_ = False
        for a in act[i]:
            e.step(a.astype(np.float64))
            if e.eval_state(goal, e._get_obs())[0]: s_ = True; break
        ok.append(s_)
    if os.environ.get("DUMP"): json.dump(dict(rows=[int(x) for x in rows], ok=[bool(x) for x in ok]), open(os.environ["DUMP"], "w"))
    return 100 * float(np.mean(ok))


@torch.no_grad()
def diag():
    pool = HO; r = torch.as_tensor(np.random.default_rng(9).choice(pool, 4096, replace=False), device=dev)
    z = torch.cat([enc(obsr(r[i:i + 1024])) for i in range(0, 4096, 1024)]).cpu().double()
    s = S_t[r]; y = ((torch.stack([s[:, 0], s[:, 1], s[:, 2], s[:, 3], torch.cos(s[:, 4]), torch.sin(s[:, 4])], 1) - MU) / SD).cpu().double()
    Xa = torch.cat([z, torch.ones(len(z), 1, dtype=z.dtype)], 1); W = torch.linalg.solve(Xa[:3072].T @ Xa[:3072] + 1e-3 * torch.eye(Xa.shape[1], dtype=z.dtype), Xa[:3072].T @ y[:3072])
    r2 = (1 - ((Xa[3072:] @ W - y[3072:]) ** 2).mean(0) / y[3072:].var(0)).tolist()
    pm = torch.randperm(4096, generator=torch.Generator().manual_seed(0))
    a, b = (z[pm] - z).norm(dim=1), (y[pm] - y).norm(dim=1); a, b = a - a.mean(), b - b.mean()
    return dict(probe_r2=sum(r2) / 6, probe_r2_agent=(r2[0] + r2[1]) / 2, probe_r2_block=(r2[2] + r2[3]) / 2, probe_r2_angle=(r2[4] + r2[5]) / 2, align=float((a * b).sum() / (a.norm() * b.norm())))


DG_ = diag(); print("DIAG", json.dumps({k: round(v, 3) for k, v in DG_.items()}), flush=True)
os.makedirs(os.path.join(HERE, "ckpts"), exist_ok=True)
if not LOAD: torch.save(dict(enc=enc.state_dict(), pred=pred.state_dict(), preds=preds.state_dict()), os.path.join(HERE, f"ckpts/{M}{TAG}_s{SEED}.pt"))
t1 = time.time(); succ = plan_eval(NS=int(os.environ.get("CEM_NS", 300)), IT=int(os.environ.get("CEM_IT", 30)), NE=int(os.environ.get("CEM_NE", 30)))
out = dict(method=M + TAG, K=K, D=D, lam=LAM, steps=STEPS, seed=SEED, params=n_model, success=succ, diag=DG_, train_time=t1 - t0, log=log)
print("RESULT", M + TAG, "params", n_model, "succ", succ, f"train {t1 - t0:.0f}s", flush=True)
os.makedirs(os.path.join(HERE, "results/runs"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, f"results/runs/{M}{TAG}_s{SEED}.json"), "w"), indent=1)
