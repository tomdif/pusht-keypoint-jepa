# Keypoint JEPA on PushT: 50/50 open-loop planning with a 430k-parameter model and no stop-gradient

A small JEPA world model for PushT that plans from pixels. It's trained end to end with no stop-gradient and evaluated with strictly open-loop CEM planning on a flat L2 latent cost.

**Result.** A **429,649-parameter** JEPA, trained for **15k steps** from **48×48 grayscale pixels** with **no stop-gradient and no EMA target**, solves:

- **50/50** episodes under strict open-loop flat-L2 CEM when the goal is 15 steps ahead (seed 0: 50/50 in 7 of 10 planner seeds; every seed is ≥ 48/50; 93–96% over 100 episodes across 6 seeds);
- **0.97 R²** for 32-step open-loop latent rollouts.

When the goal is 25 steps ahead it reaches 86% (6-seed mean). That matches an oracle that plans on the *true state* with the same learned predictor (87–89%). At that distance even the real simulator, used as a perfect model, tops out at 95%.

The ingredient that mattered most was **not** the anti-collapse regularizer. It was the **latent format: soft-argmax keypoints**, plus three losses that make keypoints split between the two objects instead of piling onto one.

---

## 1. Protocol

| | |
|---|---|
| Data | LeWM PushT expert dataset (18,685 episodes, 2.34M transitions), state + action only; frames are rendered on the GPU from state |
| Observation | 48×48 grayscale, frameskip 1 |
| Held-out set | 10% of episodes (fixed RNG); 100 evaluation start states drawn from them with a fixed RNG |
| Goal | the dataset state `d` steps later (default `d = 25`, LeWM's setting); results reported for d = 10/15/20/25 |
| Planner | CEM, 300 samples × 30 iterations, 30 elites, σ floor 0.02, horizon = `d` single-step actions |
| Cost | flat squared L2 between the predicted final latent and the goal latent (no per-step cost, no learned value) |
| Execution | **strictly open-loop**: plan once, execute all `d` actions, no replanning |
| Success | the env's own `eval_state` rule (agent + block position error < 20 and block angle error < π/9), checked at every executed step |
| "50-episode" score | the first 50 of the 100 fixed evaluation episodes (`EVAL_N=50`, the default) |

Goal distance strongly affects difficulty under open-loop planning, so we report d = 10, 15, 20 and 25.

## 2. Headline results

Success rate (%) for the recipe in §3, 6 training seeds, 100 evaluation episodes each. "First 50" is the default 50-episode evaluation (`EVAL_N=50`).

| Goal distance d | Real simulator as the model (ceiling) | Recipe, 6 seeds | Recipe, first 50 | Ensemble of the 6 models |
|---|---|---|---|---|
| 10 | 99 | 98, 99, 98, 99, 98, 98 | 48–49 / 50 | **100 (50/50)** |
| **15** | 100 | **95, 96, 93, 94, 94, 95** (mean 94.5) | **50/50 (seed 0)**, 48–49 others | 97 (50/50) |
| 20 | 97 | 89, 91, 87, 92, 90, 91 | 42–47 / 50 | 93 |
| 25 | 95 | 90, 84, 82, 91, 85, 85 (mean 86.2) | 45–46 / 50 | 92 (48/50) |

Notes:
- The ensemble uses ~2.6M parameters. It's a diagnostic of where the remaining error lives, not the main model.
- At d ≤ 15 a single ~430k model is at or near the simulator ceiling.
- At d = 25 even the real simulator fails 5% of episodes under the flat-L2 open-loop cost, so no model can be expected to score 50/50 reliably there.
- Per-episode outcomes for every row are in `results/episodes/`.

Model size: encoder 94,385 + predictor 335,264 = **429,649** parameters. Latent: 16 keypoints × (x, y) = 32 dims.

### 50-episode runs at d = 15 (`EVAL_N=50`)

| Model | Planner seed | Success |
|---|---|---|
| seed 0 | default + CEM_SEED 1–9 (10 runs) | **50/50 in 7 of 10 runs** (others 49, 48, 48) |
| seeds 1–5 | default | 48, 48, 48, 49, 49 / 50 |

CEM is stochastic, so the exact score depends on the device's RNG stream: on an RTX PRO 6000, seed 0 with the default planner seed gives 50/50; on Apple MPS the same command gave 49/50. Reproduce with:
`bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _check KP_LOGT=0 ADD_SIG=0.03 INV=1 d=15 EVAL_N=50 [CEM_SEED=k]` (after copying `checkpoints/*.pt` to `ckpts/`).

## 3. The recipe

```
KP_LOGT=0 ADD_SIG=0.03 INV=1 python jepa_pusht.py kp_eqvrec 15000 <seed>
```

**Encoder: soft-argmax keypoints.**
- Network: conv 1→32 (stride 2, to 24×24), then three 3×3 conv-64 layers, then a 1×1 conv to 16 heatmaps.
- Each heatmap is put through a spatial softmax; the keypoint is its expected (x, y), scaled ×3.
- Inverse temperature `exp(KP_LOGT)` is learnable and starts at 1.

**Predictor.**
- Residual MLP on `[z_{t-1}, z_t, a_t]` predicting `z_{t+1}`: hidden 384, two LayerNorm hidden layers.
- Trained with a **16-step open-loop rollout loss** (MSE against the online encoder's latents, **no stop-gradient, no EMA**).

**Losses, besides the rollout loss** (λ = 0.1):

| Term | What it does | Why it's needed |
|---|---|---|
| **Shift-equivariance** (`10·λ`) | Translate the whole scene by up to ±60 world units; every keypoint must move by exactly the matching soft-argmax amount | Keypoints can't park on the static background, and their motion stays at full scale, so the latent stays "loud" (std ≈ 1) without a variance term |
| **Keypoint reconstruction** (`LAM_REC=1`) | A small decoder must redraw the frame from Gaussian blobs at the keypoints alone | Forces the *block* to be covered: its position and angle are most of the pixels |
| **Inverse dynamics** (`INV=1`) | An MLP predicts `a_t` from `(z_t, z_{t+1})` | Actions only move the agent, so this forces keypoints onto the *agent* |
| **Light SIGReg** (`ADD_SIG=0.03`) | Epps–Pulley Gaussianity test on the latent batch | Balances how much agent vs. block count in L2 distance, i.e. in the planner's cost |

Plus a restart rule:
- Every 500 steps, from step 1000 to 60% of training, keypoints that are dead (tiny variance) or duplicates (sitting on another keypoint) get their heatmap filter re-initialized.

Optimizer: AdamW, lr 1e-3, OneCycle, batch 128, 15k steps. On a shared RTX PRO 6000 with 6–8 runs at once, one run took 50–100 min.

## 4. How we got there

### 4.1 Pixel CNN encoders don't work, whatever the anti-collapse method

The same predictor and protocol at d = 25, with a CNN encoder (fully connected to 32 dims):

| Method | Success (%) | Notes |
|---|---|---|
| EMA → SIGReg | 20 / 26 | best pixel result |
| SIGReg | 17 / 13 | |
| VICReg | 12 | |
| EMA target | 11 | |
| EMA + LayerNorm | 9 | |
| Stop-gradient | 8 | |
| EMA + LayerNorm + DCT spectral loss (E2EWAM-style) | 7 | |
| LayerNorm, no SG | 3 | collapsed |
| SIGReg on a BN projector | 1 | |
| Pixel reconstruction | 0 | |

The non-collapsed pixel latents still fail, because the **block angle isn't encoded**: a linear probe on angle gets R² of only 0.28–0.36. Latent distance is also only weakly aligned with state distance (Pearson ≈ 0.48). Swapping regularizers doesn't fix either.

### 4.2 Keypoints fix the angle, but the real collapse is "object monopolization"

Keypoint encoder at d = 25:

| Variant | Success (%) | Where the 16 keypoints went | Angle probe R² | Distance alignment |
|---|---|---|---|---|
| kp + SIGReg λ0.1 | 75 / 66 / 68 | mixed | 0.80–0.88 | 0.76–0.79 |
| kp + SIGReg λ0.03 | 79 / 75 / 74 | mixed | 0.77–0.92 | 0.78–0.85 |
| kp + hinge on keypoint std | 46 / 41 | **all on the agent** | 0.13–0.17 | 0.75 |
| kp + shift-equivariance | 25 / 34 | **all on the block** | | |
| kp + equivariance + reconstruction | 50 / 47 | **all 16 on the block** | 0.94–0.96 | 0.75 |
| kp + SIGReg λ0.03 + inverse dynamics | 73 / 69 | 12 agent / 2 block | 0.09–0.14 | 0.75 |
| kp + equiv. + recon. + inverse dynamics | 70 / 75 | | 0.90–0.95 | 0.83–0.84 |
| kp + equiv. + recon. + SIGReg 0.03 | 11 / 84 | seed 0 starved the agent | | 0.81–0.83 |
| **kp + equiv. + recon. + inverse dynamics + SIGReg 0.03** | **90 / 84 / 82 / 91 / 85 / 85** | **4–5 agent / 10–11 block, every seed** | 0.89–0.94 | **0.85–0.89** |
| kp + EMA / stop-gradient / LayerNorm / VICReg | 11–22 / 4–22 / 2–3 / 15 | quiet or collapsed | | |

Reading the table:
- Success tracks one thing: **whether both objects get keypoints, in sensible proportion**.
- Each auxiliary loss pulls keypoints toward one object:
  - equivariance + reconstruction pulls them to the block;
  - inverse dynamics and variance terms pull them to the agent.
- Only the combination gives a stable split. With it, latent L2 lines up with physical distance about as well as the oracle's (0.85–0.89).

Keypoint allocation per checkpoint comes from `tools/kp_alloc.py`.

### 4.3 The latent space

![3D PCA of the latent](docs/pca3d_s0.png)

3D PCA of the seed-0 model's 32-d latent on 6,000 held-out frames.
- Position is laid out smoothly: PC1 (38% of variance) follows horizontal position and PC2 (32%) vertical position, for both the agent and the block, with no folds or breaks. That's what lets plain L2 distance in the latent work as the planning cost.
- The cloud is a filled volume rather than a thin sheet, as expected for a scene with about 5 degrees of freedom encoded fairly directly.
- Block angle is only partly in the top 3 components (PC3, |r| ≈ 0.45), so it looks speckled here. It's still fully in the latent: a linear readout recovers it at R² 0.90.

Made with `tools/pca_latents.py` (encode frames) and `tools/plot_pca3d.py` (plot).

### 4.4 What limits the result at d = 25

| Test | Result | Conclusion |
|---|---|---|
| Oracle: true state + the same learned predictor | 87 / 89 | the encoder is no longer the bottleneck |
| CEM 1000×50 / 3000×50 on the 6 checkpoints | mean 86.0 / 86.5 (vs 86.2) | not search-limited |
| 30k training steps | 83 / 85 / 87 / 87 | not under-trained |
| 32-step rollout loss | 84 / 80 | worse |
| Same checkpoint, 8 planner seeds | 84–89; 94/100 episodes solved by at least one seed | the outcome on borderline episodes depends on which near-optimal plan CEM picks |
| Episodes failed by ≥ 4 of 6 seeds | 11, of which only 3 also fail in the real simulator | most failures are model error, not hard episodes |
| Same budget split into 2 / 3 / 4 predictor heads on one encoder | 86 / 87 / 85.5 | predictor variance isn't the issue |
| Averaging the planning cost over 2 / 3 / 6 separately trained models | 86 / 86 / **92** | averaging *encoders* helps |

So at d = 25 the remaining gap to the 95% simulator ceiling is mostly the **latent metric**: how each encoder's L2 weighs agent position, block position and block angle against the env's success rule. Averaging six encoders' metrics recovers most of it. Shorter goals (d ≤ 15) make the metric matter far less, which is where single models hit 50/50.

## 5. Limitations

- **Goal distance matters.** 50/50 at d = 15 holds for one of 6 seeds (the others get 48–49); at d = 25 single models average 86%.
- **50-episode scores are noisy.** At a true rate of 95%, a run comes out 50/50 only ~8% of the time. We report 100-episode rates and multiple seeds for that reason.
- **Timing was measured on a shared GPU** (6–8 concurrent runs), so wall-clock numbers aren't single-job figures.
- **Pixel methods got fewer seeds** (1–2 each) than the keypoint variants, because they failed by wide margins.

## 6. Reproduce

```bash
pip install -r requirements.txt

# data: download pusht_expert_train.h5 from https://huggingface.co/collections/quentinll/lewm (see the LeWM README), then
python prep_data.py /path/to/pusht_expert_train.h5      # -> local_pusht/pusht_state.npz

# train + evaluate the recipe (prints RESULT ... succ X; writes results/runs/*.json and ckpts/*.pt)
KP_LOGT=0 ADD_SIG=0.03 INV=1 EVAL_N=100 TAG=_sig03inv python jepa_pusht.py kp_eqvrec 15000 0
# or: bash scripts/train1.sh kp_eqvrec 0 _sig03inv KP_LOGT=0 ADD_SIG=0.03 INV=1

# or skip training: the 6 recipe checkpoints are in checkpoints/  (mkdir -p ckpts && cp checkpoints/*.pt ckpts/)
bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _d15check KP_LOGT=0 ADD_SIG=0.03 INV=1 d=15 EVAL_N=50   # seed 0: 50/50 on CUDA in 7/10 planner seeds

# re-evaluate a checkpoint at another goal distance / planner budget / as an ensemble
bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _d15 KP_LOGT=0 ADD_SIG=0.03 INV=1 d=15
bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _ens6 KP_LOGT=0 ADD_SIG=0.03 INV=1 ENS=ckpts/eqvrec_kp_sig03inv_s1.pt,ckpts/eqvrec_kp_sig03inv_s2.pt

# real-simulator ceiling (CPU, shard with OFF): N episodes, goal distance, CEM samples, iterations
OFF=0 python sim_ceiling.py 100 25 300 30

# tables
python tools/summarize.py          # one line per run
python tools/kp_alloc.py           # agent / block keypoint allocation per checkpoint
python tools/failure_overlap.py    # per-episode failure overlap: simulator vs oracle vs recipe
KP_LOGT=0 python tools/pca_latents.py checkpoints/eqvrec_kp_sig03inv_s0.pt lat.npz && python tools/plot_pca3d.py lat.npz docs/pca3d_s0.png
```

Baselines: `python jepa_pusht.py {oracle,sg,ema,recon,sigreg,vicreg,emasig,ln,emaln,emaln_spec,sigproj}`; prefix `kp_` for the keypoint encoder. All options are documented at the top of `jepa_pusht.py`.

## 7. Layout

```
jepa_pusht.py         encoders (CNN / keypoint), predictor, all losses, training, CEM evaluation, probes
sim_ceiling.py        same open-loop CEM with the true simulator as the model
prep_data.py          LeWM .h5 -> local_pusht/pusht_state.npz
scripts/              train1.sh (train + eval one config), eval1.sh (eval a saved checkpoint)
tools/                summarize.py, kp_alloc.py, failure_overlap.py, pca_latents.py + plot_pca3d.py (latent PCA figure)
docs/                 figures
results/runs/         one JSON per run: config, success, training log, probes
checkpoints/          the 6 recipe checkpoints (seeds 0-5), eqvrec_kp_sig03inv_s*.pt
results/episodes/     per-episode success for the diagnostic evaluations (sim_*.txt = simulator ceiling)
local_pusht/stable_worldmodel/   trimmed copy of the PushT env from stable-worldmodel (MIT, see its LICENSE)
```

## Acknowledgements

- PushT environment: [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) (MIT). A trimmed, PushT-only copy is vendored here under its license.
- Dataset and evaluation conventions: [LeWM](https://github.com/lucas-maes/le-wm). The dataset isn't redistributed here.
- SIGReg follows LeJEPA / LeWM. Keypoint encoders follow the spatial-softmax line of work (Levine et al. 2016; Jakab et al. 2018; Kulkarni et al. 2019, Transporter).

License: MIT (code in this repo, excluding `local_pusht/stable_worldmodel`, which keeps its own MIT notice).
