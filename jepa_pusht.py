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
               Real-frame recipe: PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 KP_LOGT=0 ADD_SIG=0.03 INV=1 RTD=1 python jepa_pusht.py kp_eqvrec 15000 0
               RTD=w (random-teacher distillation: an MLP from the keypoints predicts the standardized features of a frozen,
                      randomly initialized conv net on the same frame; label-free; RSEED teacher seed, RCH teacher channels, 8)
               method rtd (kp_rtd): only the RTD / INV / ADD_SIG terms, no equivariance or reconstruction
  LeWM-protocol evaluation (see README section 5):
               MPC=1 (closed loop: plan MPC_H steps, execute MPC_K, re-observe, replan; budget MPC_BUDGET; LeWM = 25/25/50)
               ROWS=lewm (LeWM's own start states: any dataset row with >= d+1 steps left, rng seed 42)
  planner-cost experiments (none beat plain terminal L2; kept for reproducibility):
               COST_MIN=1 (score a rollout by its best step)  TDH=head.pt (learned temporal-distance cost; trained on first use)
               TDW (mix weight with L2)  KPW=wa,wb (weight agent/block keypoints; labels from state, diagnostic only)
  training variants: ROTEQ=1 (rotation equivariance, real frames)  ROTMAX (deg, 45)
               ANGSUP=1 (STATE-SUPERVISED: pins keypoints 0,1 to the T's crossbar using the true block pose)  KPW01=w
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


def rot_img(x, th):                                    # rotate images by th [B] radians about the centre; uncovered area = 0
    c, s_ = torch.cos(th), torch.sin(th); z0 = torch.zeros_like(c)
    A = torch.stack([torch.stack([c, s_, z0], -1), torch.stack([-s_, c, z0], -1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)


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
RTD = float(os.environ.get("RTD", 0)); rtdec = None     # random-teacher distillation: keypoints -> MLP -> features of a FROZEN RANDOM conv net
if RTD > 0:                                            # (no pretraining, no labels; label-free keypoint recipe)
    with torch.random.fork_rng(devices=[]):            # PyTorch default init from its own seed; leaves the training RNG untouched
        torch.manual_seed(int(os.environ.get("RSEED", 0)) + 1000)
        rteach = nn.Sequential(nn.Conv2d(CH, 32, 5, 1, 2), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(),
                               nn.Conv2d(64, int(os.environ.get("RCH", 8)), 3, 1, 1), nn.Flatten())
    rteach = rteach.to(dev).eval().requires_grad_(False)
    with torch.no_grad():
        _r = torch.as_tensor(np.random.default_rng(5).choice(TR, 4096, replace=False), device=dev)
        _f = torch.cat([rteach(obsr(_r[i:i + 1024])) for i in range(0, 4096, 1024)])
        RT_MU, _sd = _f.mean(0), _f.std(0); RT_SD = _sd.clamp_min(0.05 * _sd.median())
    rtdec = nn.Sequential(nn.Linear(D, 768), nn.GELU(), nn.Linear(768, 768), nn.GELU(), nn.Linear(768, 768), nn.GELU(), nn.Linear(768, _f.shape[1])).to(dev)
    print("RTD teacher dims", _f.shape[1], flush=True)
_k = torch.arange(K, dtype=torch.float32)                                   # orthonormal DCT-II over the K rollout steps
UDCT = torch.cos(np.pi / K * (_k[None] + 0.5) * _k[:, None]) * torch.sqrt(torch.tensor(2.0 / K)); UDCT[0] /= np.sqrt(2.0); UDCT = UDCT.to(dev)
WDCT = torch.tensor([1.0] + [float(os.environ.get("AC_W", 2.0))] * (K - 1), device=dev)   # E2EWAM AC:DC = 2:1
params = list(preds.parameters()) + ([] if M == "oracle" else list(enc.parameters())) + (list(dec.parameters()) if dec else []) + (list(proj.parameters()) if proj else []) + (list(inv.parameters()) if inv is not None else []) + (list(rtdec.parameters()) if rtdec is not None else [])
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


TLOC = torch.tensor([[-45., 15.], [45., 15.]], device=dev)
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
        ROTEQ = float(os.environ.get("ROTEQ", 0))
        if ROTEQ > 0 and PIX:                              # rotation-equivariance: rotate the frame, keypoints must rotate with it
            th = (torch.rand(BS, device=dev) * 2 - 1) * float(os.environ.get("ROTMAX", 45)) * np.pi / 180
            zr = enc(rot_img(x.view(K + 2, BS, CH, RES, RES)[1], th)); c_, s_ = torch.cos(th)[:, None], torch.sin(th)[:, None]
            exr = torch.cat([c_ * zf[:, :nk] - s_ * zf[:, nk:], s_ * zf[:, :nk] + c_ * zf[:, nk:]], 1)
            reg = reg + ROTEQ * LAM * 10 * F.mse_loss(zr, exr)
        if M == "eqvrec": reg = reg + float(os.environ.get("LAM_REC", 1.0)) * F.mse_loss(dec(zf), x.view(K + 2, BS, CH, RES, RES)[1])
    elif M == "rtd": reg = torch.zeros((), device=dev)          # only the RTD / INV / ADD_SIG terms below
    elif M == "kvar": reg = LAM * F.relu(1 - torch.sqrt(zf.var(0) + 1e-4)).mean()
    elif M == "recon": reg = F.mse_loss(dec(zf), x.view(K + 2, BS, CH, RES, RES)[1])
    if ADD_SIG > 0: reg = reg + ADD_SIG * sigreg(zf)
    if INV > 0: reg = reg + INV * F.mse_loss(inv(torch.cat([z[1:K + 1].reshape(-1, D), z[2:K + 2].reshape(-1, D)], 1)), aa.reshape(-1, 2))
    if RTD > 0:
        x1 = x.view(K + 2, BS, CH, RES, RES)[1]
        with torch.no_grad(): ft = (rteach(x1) - RT_MU) / RT_SD
        reg = reg + RTD * F.mse_loss(rtdec(zf), ft)
    ANGSUP = float(os.environ.get("ANGSUP", 0))
    if ANGSUP > 0 and KPENC:                               # STATE-SUPERVISED variant: keypoints 0,1 pinned to the T's crossbar
        nk = D // 2; s1 = ss[1]; kps = float(os.environ.get("KP_SCALE", 3.0))   # (local (-45,15) and (45,15)), so their direction = block angle
        c_, s_ = torch.cos(s1[:, 4:5]), torch.sin(s1[:, 4:5]); lx, ly = TLOC[:, 0], TLOC[:, 1]
        wx = s1[:, 2:3] + c_ * lx - s_ * ly; wy = s1[:, 3:4] + s_ * lx + c_ * ly
        tomap = lambda w: ((w / 512 * (RES // 2) - 0.5) / (RES // 2 - 1) * 2 - 1) * kps      # world -> soft-argmax grid coords
        reg = reg + ANGSUP * F.mse_loss(torch.cat([zf[:, 0:2], zf[:, nk:nk + 2]], 1), torch.cat([tomap(wx), tomap(wy)], 1))
    loss = lp + reg
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if KPENC and M in ("eqvrec", "rtd") and step % 500 == 0 and 1000 <= step < STEPS * 0.6:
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


def eval_rows(n, d):
    """Evaluation start rows. Default: 100 held-out start states (fixed RNG), first n. ROWS=lewm: LeWM's own sampling
    (le-wm eval.py: any dataset row with step_idx <= ep_len - d - 1, rng seed 42, n draws without replacement, sorted)."""
    if os.environ.get("ROWS") == "lewm":
        valid = np.nonzero(ST <= EPLEN[EP] - d - 1)[0]
        g = np.random.default_rng(int(os.environ.get("ROWS_SEED", 42)))
        return np.sort(valid[g.choice(len(valid) - 1, size=n, replace=False)])
    ge = np.random.default_rng(1000); cand = HO[(ST[HO] + d < EPLEN[EP[HO]])]
    return np.sort(cand[ge.choice(len(cand), 100, replace=False)])[:n]


@torch.no_grad()
def plan_eval(n=EVAL_N, d=DG, NS=300, NE=30, IT=30):
    enc.eval(); preds.eval()
    if os.environ.get("CEM_SEED"): torch.manual_seed(int(os.environ["CEM_SEED"]))
    rows = eval_rows(n, d)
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
            c_ = roll_cost(q_, za, zb, Af, d, zg.repeat_interleave(NS, 0), NS).view(n, NS)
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


COST_MIN = int(os.environ.get("COST_MIN", 0)); TDW = float(os.environ.get("TDW", 1.0)); tdh = None


class TDH(nn.Module):                                  # learned temporal distance: (z, z_goal) -> expert steps between them / 10
    def __init__(s, h=256):
        super().__init__(); s.net = nn.Sequential(nn.Linear(3 * D, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, a, b): return F.softplus(s.net(torch.cat([a, b, b - a], -1))).squeeze(-1)


def train_tdh(path, steps=int(os.environ.get("TDH_STEPS", 4000)), B=1024, KM=60):
    """Self-supervised: pairs (frame t, frame t+k) from the same training episode, target min(k, KM); 20% pairs from
    random other rows, target KM. Encoder frozen. No state labels used."""
    h = TDH().to(dev); o = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=1e-4); enc.eval(); g = np.random.default_rng(SEED + 7)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, 1e-3, total_steps=steps, pct_start=0.05)
    def pairs(pool, B):
        ra = pool[g.integers(0, len(pool), B)]; k = np.minimum(g.integers(0, KM + 21, B), EPLEN[EP[ra]] - 1 - ST[ra]); rb = ra + k
        tg = np.minimum(k, KM).astype(np.float32); neg = g.random(B) < 0.2; rb[neg] = pool[g.integers(0, len(pool), neg.sum())]; tg[neg] = KM
        with torch.no_grad(): za, zb = enc(obsr(torch.as_tensor(ra, device=dev))), enc(obsr(torch.as_tensor(rb, device=dev)))
        return za, zb, torch.as_tensor(tg, device=dev), torch.as_tensor(~neg, device=dev)
    for it in range(steps):
        za, zb, tg, _ = pairs(TR, B)
        za = za + 0.03 * torch.randn_like(za)                 # rollouts are slightly off the encoder manifold
        loss = F.smooth_l1_loss(h(za, zb), tg / 10); o.zero_grad(); loss.backward(); o.step(); sch.step()
    h.eval()
    with torch.no_grad():
        za, zb, tg, pos = pairs(HO, 4096); pr = h(za, zb) * 10
        print("TDH", json.dumps(dict(mae_steps=round(float((pr - tg)[pos].abs().mean()), 2), corr=round(float(torch.corrcoef(torch.stack([pr[pos], tg[pos]]))[0, 1]), 3))), flush=True)
    torch.save(h.state_dict(), path); return h


CW = None                                             # optional per-latent-dim cost weights (KPW)


def lat_cost(zb, zgr, NS):
    c = (((zb - zgr) ** 2) * CW).sum(-1) if CW is not None else ((zb - zgr) ** 2).sum(-1)
    if tdh is None: return c
    t = tdh(zb, zgr)
    if TDW >= 1: return t
    cv, tv = c.view(-1, NS), t.view(-1, NS)
    return ((1 - TDW) * cv / (cv.median(1, keepdim=True).values + 1e-8) + TDW * tv / (tv.median(1, keepdim=True).values + 1e-8)).reshape(-1)


def roll_cost(q_, za, zb, Af, H, zgr, NS):             # terminal cost, or (COST_MIN=1) best cost over the whole rollout
    best = None
    for h in range(H):
        za, zb = zb, q_(za, zb, Af[:, h])
        if COST_MIN or h == H - 1:
            c = lat_cost(zb, zgr, NS); best = c if best is None else torch.minimum(best, c)
    return best


@torch.no_grad()
def plan_mpc(n=EVAL_N, d=DG, NS=300, NE=30, IT=30):
    """Closed-loop (receding-horizon) evaluation: plan H steps with CEM, execute the first KX, re-observe, replan; budget BUD steps.
    Observations of reached states are rendered by the simulator itself (real frames) or by our renderer (PIX=0)."""
    H, KX, BUD = int(os.environ.get("MPC_H", 25)), int(os.environ.get("MPC_K", 5)), int(os.environ.get("MPC_BUDGET", 50))
    enc.eval(); preds.eval()
    if os.environ.get("CEM_SEED"): torch.manual_seed(int(os.environ["CEM_SEED"]))
    rows = eval_rows(n, d); r = torch.as_tensor(rows, device=dev); rp = torch.as_tensor(np.where(ST[rows] > 0, rows - 1, rows), device=dev)
    zg = enc(obsr(r + d)); zp, zc = enc(obsr(rp)), enc(obsr(r))
    envs = []
    for row in rows:
        e = PushT(); e.reset(seed=0); e._set_state(S_all[row]); e._set_goal_state(S_all[row + d].astype(np.float64)); envs.append(e)
    rend = PushT(); rend.reset(seed=0)
    def enc_states(sts):
        if PIX and M != "oracle":
            ims = []
            for st_ in sts: rend._set_state(np.asarray(st_, np.float64)); ims.append(rend.render())
            x = torch.from_numpy(np.stack(ims)).to(dev).permute(0, 3, 1, 2).float()
            x = F.interpolate(x, size=(RES, RES), mode="area").round().clamp(0, 255) / 127.5 - 1
            x = x.mean(1, keepdim=True) if GRAY else x
            return enc(x - BG if BGSUB else x)
        return enc(obs(torch.as_tensor(np.stack(sts)[:, :5], device=dev, dtype=torch.float32)))
    done = np.zeros(n, bool); mu = torch.zeros(n, H, 2, device=dev); last = [None] * n; prev = [None] * n
    for t in range(0, BUD, KX):
        sd = torch.ones_like(mu)
        for it in range(IT):
            A = (mu[:, None] + sd[:, None] * torch.randn(n, NS, H, 2, device=dev)).clamp(-3, 3); A[:, 0] = mu
            Af = A.reshape(n * NS, H, 2); za, zb = zp.repeat_interleave(NS, 0), zc.repeat_interleave(NS, 0)
            cost = roll_cost(pred, za, zb, Af, H, zg.repeat_interleave(NS, 0), NS).view(n, NS)
            el = A.gather(1, cost.topk(NE, largest=False).indices[:, :, None, None].expand(-1, -1, H, 2))
            mu, sd = el.mean(1), el.std(1) + 0.02
        act = mu[:, :KX].cpu().numpy() * A_STD
        for i, e in enumerate(envs):
            for k in range(KX):
                if done[i]: break
                prev[i] = last[i] if last[i] is not None else None
                e.step(act[i, k].astype(np.float64)); last[i] = np.asarray(e._get_obs(), np.float64)
                if e.eval_state(S_all[rows[i] + d].astype(np.float64), e._get_obs())[0]: done[i] = True
        if done.all(): break
        live = [i for i in range(n)]
        zc = enc_states([last[i] for i in live]); zp = enc_states([prev[i] if prev[i] is not None else last[i] for i in live])
        mu = torch.cat([mu[:, KX:], torch.zeros(n, KX, 2, device=dev)], 1)
    if os.environ.get("DUMP"): json.dump(dict(rows=[int(x) for x in rows], ok=[bool(x) for x in done]), open(os.environ["DUMP"], "w"))
    return 100 * float(done.mean())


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
if os.environ.get("TDH"):
    tdh = TDH().to(dev)
    if os.path.exists(os.environ["TDH"]): tdh.load_state_dict(torch.load(os.environ["TDH"], map_location=dev)); tdh.eval()
    else: tdh = train_tdh(os.environ["TDH"])
    tdh.requires_grad_(False)
if os.environ.get("KPW01"):                           # upweight the two crossbar keypoints in the planner cost
    CW = torch.ones(D, device=dev); nk = D // 2; CW[[0, 1, nk, nk + 1]] = float(os.environ["KPW01"])
if os.environ.get("KPW") and KPENC:                 # DIAGNOSTIC: weight keypoints by the object they follow (labels via state R2)
    wa, wb = map(float, os.environ["KPW"].split(",")); enc.eval(); nk = D // 2
    rr = torch.as_tensor(np.random.default_rng(9).choice(HO, 4096, replace=False), device=dev)
    with torch.no_grad(): zz = torch.cat([enc(obsr(rr[i:i + 1024])) for i in range(0, 4096, 1024)]).cpu().numpy()
    ss = S_t[rr].cpu().numpy()
    def _r2(Y, X):
        X = np.c_[X, np.ones(len(X))]; W_ = np.linalg.lstsq(X, Y, rcond=None)[0]; return 1 - ((X @ W_ - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    lab = []
    for k in range(nk):
        kp = np.c_[zz[:, k], zz[:, nk + k]]; a_, b_ = _r2(kp, ss[:, :2]), _r2(kp, ss[:, 2:4]); lab.append("A" if a_ > b_ + .1 else ("B" if b_ > a_ + .1 else "?"))
    wk = np.array([wa if l == "A" else wb if l == "B" else 1.0 for l in lab]); CW = torch.as_tensor(np.r_[wk, wk], device=dev, dtype=torch.float32)
    print("KPW", "".join(lab), flush=True)
t1 = time.time(); succ = plan_mpc(NS=int(os.environ.get("CEM_NS", 300)), IT=int(os.environ.get("CEM_IT", 30)), NE=int(os.environ.get("CEM_NE", 30))) if os.environ.get("MPC") else plan_eval(NS=int(os.environ.get("CEM_NS", 300)), IT=int(os.environ.get("CEM_IT", 30)), NE=int(os.environ.get("CEM_NE", 30)))
out = dict(method=M + TAG, K=K, D=D, lam=LAM, steps=STEPS, seed=SEED, params=n_model, success=succ, diag=DG_, train_time=t1 - t0, log=log)
print("RESULT", M + TAG, "params", n_model, "succ", succ, f"train {t1 - t0:.0f}s", flush=True)
os.makedirs(os.path.join(HERE, "results/runs"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, f"results/runs/{M}{TAG}_s{SEED}.json"), "w"), indent=1)
