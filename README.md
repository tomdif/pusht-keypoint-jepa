# Keypoint JEPA on PushT: open-loop planning from pixels with a 430k-parameter model and no stop-gradient

A small JEPA world model for PushT that plans from pixels. It's trained end to end with no stop-gradient and evaluated with strictly open-loop CEM planning on a flat L2 latent cost.

**Result.** A **~430k-parameter** JEPA, trained for **15k steps** on the **dataset's own frames** (downsampled to 48×48 grayscale, static background subtracted) with **no stop-gradient, no EMA target and no labels**:

| Goal distance | Success, 6 seeds × 100 episodes |
|---|---|
| 15 steps | 94, 96, 95, 93, 97, 95 (**mean 95.0**) |
| 25 steps | 89, 86, 88, 87, 87, 87 (**mean 87.3**) |

Planning is strictly open-loop CEM (plan once, execute blind) on a flat L2 latent cost. Latent rollouts stay at **R² 0.96–0.97 over 32 steps**.

On renders drawn from the simulator state (a cleaner setting, used for the ablations below, without the extra loss of §4.6), the recipe gets 94.5% at 15 steps and 86.2% at 25. At 25 steps that matches an oracle that plans on the *true state* with the same learned predictor (87–89%); even the real simulator, used as a perfect model, tops out at 95% there.

**On LeWM's own evaluation protocol** (its 50 start states, replanning once, 50-step budget) the model scores **87.7% on real frames and 90% on renders**, against LeWM's published 96% at 35× the parameters. Under those rules even the real simulator, used as a perfect model with the same CEM search, reaches only 90–94%. Details and everything that didn't help are in §5.

The ingredient that mattered most was **not** the anti-collapse regularizer. It was the **latent format: soft-argmax keypoints**, plus three losses that make keypoints split between the two objects instead of piling onto one. On real frames a fourth loss helps: the keypoints must predict the features of a **frozen, randomly initialized** conv net (§4.6).

---

## 1. Protocol

| | |
|---|---|
| Data | LeWM PushT expert dataset (18,685 episodes, 2.34M transitions) |
| Observation | 48×48 grayscale, frameskip 1. Two sources: **real frames** (the dataset's own 224×224 RGB frames, area-downsampled, grayscale, minus a fixed background frame) or **renders** (drawn on the GPU from the simulator state; used for the ablation study) |
| Held-out set | 10% of episodes (fixed RNG); 100 evaluation start states drawn from them with a fixed RNG |
| Goal | the dataset state `d` steps later (default `d = 25`, LeWM's setting); results reported for d = 10/15/20/25 |
| Planner | CEM, 300 samples × 30 iterations, 30 elites, σ floor 0.02, horizon = `d` single-step actions |
| Cost | flat squared L2 between the predicted final latent and the goal latent (no per-step cost, no learned value) |
| Execution | **strictly open-loop**: plan once, execute all `d` actions, no replanning |
| Success | the env's own `eval_state` rule (agent + block position error < 20 and block angle error < π/9), checked at every executed step |
| "50-episode" score | the first 50 of the 100 fixed evaluation episodes (`EVAL_N=50`, the default) |

Goal distance strongly affects difficulty under open-loop planning, so we report d = 10, 15, 20 and 25.

## 2. Headline results

### Real frames vs renders

| Input | Goal 15 steps | Goal 25 steps | Block-angle probe R² |
|---|---|---|---|
| **Real frames, recipe (6 seeds)** | **95.0 (93–97)** | **87.3 (86–89)** | 0.88–0.92 |
| Real frames, without the random-teacher loss (6 seeds) | 94.3 (92–97) | 82.5 (78–86) | 0.79–0.85 |
| Renders, without the random-teacher loss (6 seeds) | 94.5 (93–96) | 86.2 (82–91) | 0.89–0.94 |

On real frames the recipe needs one preprocessing step, background subtraction (§4.5), and one extra loss, random-teacher distillation (§4.6). Without that loss, seed 1 scores 50/50 at d = 15 in 6 of 10 planner seeds (49/50 in the rest); the other seeds get 48, 49, 44, 48, 46. The rest of this README (the goal-distance sweep, ablations and diagnostics) uses renders, where the scene can be edited directly.

### Goal-distance sweep (renders)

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

### 50-episode runs at d = 15, renders (`EVAL_N=50`)

| Model | Planner seed | Success |
|---|---|---|
| seed 0 | default + CEM_SEED 1–9 (10 runs) | **50/50 in 7 of 10 runs** (others 49, 48, 48) |
| seeds 1–5 | default | 48, 48, 48, 49, 49 / 50 |

CEM is stochastic, so the exact score depends on the device's RNG stream: on an RTX PRO 6000, seed 0 with the default planner seed gives 50/50; on Apple MPS the same command gave 49/50. Reproduce with:
`bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _check KP_LOGT=0 ADD_SIG=0.03 INV=1 d=15 EVAL_N=50 [CEM_SEED=k]` (after copying `checkpoints/*.pt` to `ckpts/`).

## 3. The recipe

```
# real frames
PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 KP_LOGT=0 ADD_SIG=0.03 INV=1 RTD=1 python jepa_pusht.py kp_eqvrec 15000 <seed>
# renders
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
| **Shift-equivariance** (`10·λ`) | Translate the agent and block by up to ±60 world units (renders: edit the state and re-render; real frames: shift the background-subtracted frame); every keypoint must move by exactly the matching soft-argmax amount | Keypoints can't park on the static background, and their motion stays at full scale, so the latent stays "loud" (std ≈ 1) without a variance term |
| **Keypoint reconstruction** (`LAM_REC=1`) | A small decoder must redraw the frame from Gaussian blobs at the keypoints alone | Forces the *block* to be covered: its position and angle are most of the pixels |
| **Inverse dynamics** (`INV=1`) | An MLP predicts `a_t` from `(z_t, z_{t+1})` | Actions only move the agent, so this forces keypoints onto the *agent* |
| **Light SIGReg** (`ADD_SIG=0.03`) | Epps–Pulley Gaussianity test on the latent batch | Balances how much agent vs. block count in L2 distance, i.e. in the planner's cost |
| **Random-teacher distillation** (`RTD=1`, real frames only) | An MLP must predict, from the keypoints alone, the normalized features (8×12×12) of a frozen conv net with random weights (fixed seed, never trained) applied to the same frame | Gives a dense, label-free target that depends on the block's exact shape and orientation; on real frames it fixes the weak angle encoding (§4.6) |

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

### 4.5 Real frames: the static target T has to go

The dataset's frames differ from the renders: color, the board's border and, most importantly, a fixed green target T that has the same shape as the block. On real frames the equivariance loss can only shift the whole frame, target included, so it no longer stops keypoints from settling on that static T. Two seeds per variant, 100 episodes:

| Real-frame input | Goal 25 steps | Goal 15 steps | Block-angle probe R² |
|---|---|---|---|
| 48×48 color | 69 / 78 | 92 / 97 | 0.27 / 0.35 |
| 64×64 color | 81 / 79 | 90 / 95 | 0.54 / 0.66 |
| 48×48 grayscale | 78 / 70 | 93 / 91 | 0.69 / 0.66 |
| 48×48 color, background subtracted | 86 / 77 | 92 / 95 | 0.44 / 0.38 |
| 64×64 color, background subtracted | 75 / 77 | 93 / 95 | 0.51 / 0.59 |
| **48×48 grayscale, background subtracted** | **83 / 81** | **96 / 97** | **0.85 / 0.79** |

- Without background subtraction the block angle is poorly encoded (probe 0.27–0.69), and success at 25 steps drops 5–15 points.
- Subtracting a fixed background frame (the per-pixel median of 20,000 frames) leaves only the agent and block, so shifting the frame moves only the objects again, as on renders. With grayscale that restores the angle (0.79–0.85) and most of the score; 4 more seeds confirm it (table in §2).
- Color stays worse even with the background removed. A likely reason: where the grey block overlaps the green target, subtraction leaves a colored patch that changes with the overlap, a cue grayscale doesn't have.
- 64×64 doesn't help, so resolution isn't the limit.

### 4.6 Real frames: random-teacher distillation

Background subtraction leaves real frames with a weaker angle encoding than renders (probe 0.79–0.85 vs 0.89–0.94) and 4 points lower at 25 steps. The fix that worked, without labels, is a loss from an earlier keypoint project of ours: the keypoints must predict the output of a **frozen, randomly initialized** conv net run on the same frame.

- Teacher: conv 5×5 → 32, then 3×3 stride-2 convs to 64 and 64, then 3×3 to 8 channels, giving 8×12×12 = 1,152 features. PyTorch's default init from a fixed seed, never trained. Each feature is standardized over 4,096 training frames.
- Student: an MLP (32 → 768 → 768 → 768 → 1,152) reads the keypoint vector and regresses the standardized features (MSE, weight `RTD`). It's used only for training and isn't counted in the 429,649 parameters.

Three variants on real frames, seeds 0–2 (`kp_rtd` = the teacher loss with inverse dynamics and light SIGReg, without equivariance or reconstruction):

| Variant | Goal 25 steps | Goal 15 steps | LeWM protocol (§5) | Block-angle probe R² |
|---|---|---|---|---|
| Recipe without the teacher (same seeds) | 83, 81, 78 (80.7) | 96, 97, 94 (95.7) | 88, 84, 88 (86.7) | 0.79–0.85 |
| `kp_rtd`, color, no background subtraction | 79, 81, 83 (81.0) | 93, 89, 95 (92.3) | 86, 76, 84 (82.0) | 0.20–0.57 |
| `kp_rtd`, grayscale, background subtracted | 86, 83, 84 (84.3) | 94, 93, 93 (93.3) | 86, 86, 92 (88.0) | 0.50–0.88 |
| **Recipe + teacher** (`kp_eqvrec`, `RTD=1`) | **89, 86, 88 (87.7)** | **94, 96, 95 (95.0)** | **88, 90, 92 (90.0)** | **0.90** |

Seeds 3–5 of the last row: 87, 87, 87 at 25 steps, 93, 97, 95 at 15 and 88, 86, 82 on LeWM's protocol; angle 0.88–0.92. Over 6 seeds the gain at 25 steps is +4.8 points (82.5 → 87.3); every seed with the teacher is at or above the best seed without it.

- **The teacher and the recipe's losses are complementary.** Alone, the teacher gives an unreliable angle (0.20–0.88). Combined with equivariance and reconstruction it encodes the angle consistently on every seed.
- **Fewer wasted keypoints.** About 5 of 16 keypoints are restarted as dead or duplicate at each check, against about 10 without the teacher.
- **Background subtraction still matters.** On color frames with the static T left in, the teacher gives the worst angle of any variant.
- We didn't run the teacher loss on renders.

## 5. Comparison under LeWM's evaluation protocol

Everything above uses our own protocol: strictly open-loop, budget = goal distance, held-out start states. LeWM evaluates differently, so we re-ran the same checkpoints under its rules, taken from its `config/eval/pusht.yaml` and `eval.py`.

| | Our protocol (§1) | LeWM's protocol |
|---|---|---|
| Start states | 100 from held-out episodes | 50 rows of the full dataset, `rng(42)`, any row with ≥ 26 steps left (45 of the 50 fall in our training episodes, as they do for LeWM) |
| Execution | plan 25 steps once, execute blind | plan 25, execute 25, re-observe, replan; **budget 50 steps** |
| Planner | CEM 300 × 30, 30 elites | same |
| Success | env `eval_state`, any executed step | same |

After replanning, the model sees the simulator's own render of the reached state (it matches the dataset's frames to a mean absolute difference of 0.4/255). Flags: `ROWS=lewm MPC=1 MPC_H=25 MPC_K=25 MPC_BUDGET=50 EVAL_N=50 d=25`.

### 5.1 Results

Success (%) on LeWM's 50 start states, 6 seeds:

| Model | Parameters | Success | Mean |
|---|---|---|---|
| LeWM (published) | 15M | | **96.0 ± 2.8** (3 seeds) |
| DINO-WM (published by LeWM) | frozen DINOv2 | | 92.0 |
| **Ours, renders** | 0.43M | 92, 86, 86, 90, 90, 96 | **90.0** |
| **Ours, real frames** (recipe with random teacher, §4.6) | 0.43M | 88, 90, 92, 88, 86, 82 | **87.7** |
| Ours, real frames without the random teacher | 0.43M | 88, 84, 88, 84, 74, 84 | 83.7 |
| Ours, real frames + angle supervision (§5.3, uses state labels, 3 seeds) | 0.43M | 90, 90, 90 | 90.0 |
| PLDM (published by LeWM) | | | 78.0 |

Simulator ceiling: the true simulator as the model, the same CEM search and rules (`sim_ceiling_lewm.py`, per-episode results in `results/sim/lewm_ceiling.txt`):

| Cost used to rank plans | Success |
|---|---|
| flat L2 on agent + block pose, final step (as our planner) | 90 |
| flat L2, best step along the plan | 88 |
| shaped like the success rule (position / 20, angle / 20°), final step | **94** |
| shaped like the success rule, best step | 90 |

Other views of the checkpoints without the random teacher:
- LeWM's rules on our 100 held-out start states: renders 89.0, real frames 86.8.
- Open-loop (plan once, 25-step budget) on LeWM's 50 start states: renders 86.3, real frames 82.3.

Reading this:
- **Our renders sit at the ceiling of this search.** A perfect model ranked by a plain pose distance gets 90; our renders get 90.0.
- **Real frames are 2 points lower** (87.7 vs 90.0), down from 6 before the random-teacher loss. The difference is the block's angle: supervising it with state labels (§5.3) or encoding it better without labels (§4.6) both close most of the gap. The +4.0 gain from the teacher on this protocol is about 1.6 standard errors over 6 seeds, so it is likely but not certain; the +4.8 gain at 25 steps on our protocol is firm.
- **LeWM's 96 is 2 points above the best simulator ceiling we measured.** One episode is worth 2 points here, so we can't tell whether its latent cost lines up better with the success rule or the gap is noise.

### 5.2 What we tried that didn't help

All on LeWM's 50 start states and rules, applied to the checkpoints without the random teacher; 6 seeds unless noted (baseline: real frames 83.7, renders 90.0).

| Change | Real frames | Renders |
|---|---|---|
| Score each plan by its best step instead of its last (`COST_MIN=1`) | 86.3 | 87.0 |
| … and replan every 5 steps (`MPC_K=5`) | 81.3 | 88.3 |
| Learned temporal-distance cost (`TDH`; self-supervised from frame order; corr 0.89, error ≈ 6 steps) | 73.3 | 70.0 |
| … with best-step scoring and replanning every 5 steps | 69.0 | 73.7 |
| … mixed 50/50 with L2 (each step's cost normalized separately before the min, which skews it) | 59.3 | 53.7 |
| Weight block keypoints ×2 / ×4 / ×8 in the cost (labels from state, diagnostic only; `KPW`) | 85.3 / 82.7 / 80.7 | 90.7 / 90.3 / 86.0 |
| Agent keypoints ×0.5, block ×2 | 83.7 | 92.0 |
| CEM 1,000 samples (100 elites) / 3,000 (300) | 85.3 / 85.3 | 89.3 / 91.3 |
| 32 keypoints (3 seeds; same seeds with 16: real 86.7, renders 88.0) | 78.7 | 92.7 |
| Real frames at 64×64 grayscale, background subtracted (3 seeds) | 82.7 | |
| Rotation equivariance on real frames (`ROTEQ=1`, ±45°; 3 seeds) | 73.3 | |

- **Planner changes don't move the number.** Cost shape, best-step scoring, replanning frequency and search size all stay within the noise of 50 episodes.
- **The learned distance is too coarse near the goal.** An error of about 6 steps can't separate "almost there" from "there", and CEM can find rollouts it misjudges.
- **Block weighting doesn't help** because 10–12 of the 16 keypoints already sit on the block, and the success rule also needs the agent in place.
- **32 keypoints mostly duplicate each other.** About 25 of 32 are restarted as dead or duplicate every 500 steps.
- **Rotation equivariance raises the angle probe** (R² 0.92–0.95) **but makes planning worse.** A readable angle isn't the same as a latent that plans well.

### 5.3 Angle-supervised variant (uses state labels)

This variant is **not self-supervised**: it uses the simulator's true block pose during training. Keypoints 0 and 1 are pinned to two points on the T's crossbar (local (−45, 15) and (45, 15)), so the line between them points along the block's angle (`ANGSUP=1`). Everything else is the real-frame recipe. 3 seeds:

| | Real-frame recipe (same seeds) | + angle supervision |
|---|---|---|
| Block-angle probe R² | 0.79–0.85 | **0.998** |
| LeWM protocol | 88, 84, 88 (86.7) | **90, 90, 90 (90.0)** |
| … crossbar keypoints weighted ×4 in the cost (`KPW01=4`) | | 88.7 |
| Our protocol, goal 25 steps | 83, 81, 78 (80.7) | 85, 85, 79 (83.0) |
| Our protocol, goal 15 steps | 96, 97, 94 (95.7) | 90, 98, 93 (93.7) |

- **The angle is what separates real frames from renders.** With it encoded almost perfectly, real frames match renders under LeWM's rules (90.0). The label-free random teacher (§4.6) reaches the same 90.0 on the same 3 seeds (87.7 over 6) and does better at 25 steps on our protocol (87.7 vs 83.0), with a less perfect angle (0.90).
- **A perfect angle doesn't get past the ~90% ceiling of this search.**
- Checkpoints: `checkpoints/eqvrec_kp_px48gbgang_s{0,1,2}.pt`.

## 6. Limitations

- **Below LeWM on its own benchmark:** 87.7% on real frames and 90% on renders vs 96% (§5), with 35× fewer parameters and 48×48 grayscale input.
- **Real frames need two PushT-specific aids:** background subtraction assumes a static background, which holds in PushT, and the random-teacher loss (§4.6) was tested only here.

- **Goal distance matters.** At d = 15 single models average 95%; at d = 25, 86–87%.
- **50-episode scores are noisy.** At a true rate of 95%, a run comes out 50/50 only ~8% of the time. We report 100-episode rates and multiple seeds for that reason.
- **Timing was measured on a shared GPU** (6–8 concurrent runs), so wall-clock numbers aren't single-job figures.
- **Pixel methods got fewer seeds** (1–2 each) than the keypoint variants, because they failed by wide margins.

## 7. Reproduce

```bash
pip install -r requirements.txt

# data: download pusht_expert_train.h5 from https://huggingface.co/collections/quentinll/lewm (see the LeWM README), then
python prep_data.py /path/to/pusht_expert_train.h5      # -> local_pusht/pusht_state.npz

# real frames: shrink the dataset's frames once (~6 min on a GPU, 16 GB at 48 px), then train with PIX=1
python prep_frames.py /path/to/pusht_expert_train.h5 48       # -> local_pusht/px48.npy
PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 KP_LOGT=0 ADD_SIG=0.03 INV=1 RTD=1 EVAL_N=100 TAG=_px48gbgeqrtd python jepa_pusht.py kp_eqvrec 15000 0
# or evaluate a shipped real-frame checkpoint (mkdir -p ckpts && cp checkpoints/*.pt ckpts/)
bash scripts/eval1.sh kp_eqvrec 0 _px48gbgeqrtd _check KP_LOGT=0 ADD_SIG=0.03 INV=1 RTD=1 PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 d=25
# without the random teacher (seed 1: 50/50 at d=15 on CUDA in 6/10 planner seeds)
bash scripts/eval1.sh kp_eqvrec 1 _px48gbg _check KP_LOGT=0 ADD_SIG=0.03 INV=1 PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 d=15 EVAL_N=50

# renders: train + evaluate the recipe (prints RESULT ... succ X; writes results/runs/*.json and ckpts/*.pt)
KP_LOGT=0 ADD_SIG=0.03 INV=1 EVAL_N=100 TAG=_sig03inv python jepa_pusht.py kp_eqvrec 15000 0
# or: bash scripts/train1.sh kp_eqvrec 0 _sig03inv KP_LOGT=0 ADD_SIG=0.03 INV=1

# or skip training: the 6 recipe checkpoints are in checkpoints/  (mkdir -p ckpts && cp checkpoints/*.pt ckpts/)
bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _d15check KP_LOGT=0 ADD_SIG=0.03 INV=1 d=15 EVAL_N=50   # seed 0: 50/50 on CUDA in 7/10 planner seeds

# re-evaluate a checkpoint at another goal distance / planner budget / as an ensemble
bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _d15 KP_LOGT=0 ADD_SIG=0.03 INV=1 d=15
bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _ens6 KP_LOGT=0 ADD_SIG=0.03 INV=1 ENS=ckpts/eqvrec_kp_sig03inv_s1.pt,ckpts/eqvrec_kp_sig03inv_s2.pt

# real-simulator ceiling (CPU, shard with OFF): N episodes, goal distance, CEM samples, iterations
OFF=0 python sim_ceiling.py 100 25 300 30

# LeWM's protocol (section 5): its 50 start states, plan 25 / execute 25 / replan, budget 50
bash scripts/eval1.sh kp_eqvrec 0 _sig03inv _LR KP_LOGT=0 ADD_SIG=0.03 INV=1 ROWS=lewm EVAL_N=50 d=25 MPC=1 MPC_H=25 MPC_K=25 MPC_BUDGET=50
bash scripts/eval1.sh kp_eqvrec 0 _px48gbgeqrtd _LR KP_LOGT=0 ADD_SIG=0.03 INV=1 RTD=1 PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 ROWS=lewm EVAL_N=50 d=25 MPC=1 MPC_H=25 MPC_K=25 MPC_BUDGET=50
bash scripts/eval1.sh kp_eqvrec 0 _px48gbg _LR KP_LOGT=0 ADD_SIG=0.03 INV=1 PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 ROWS=lewm EVAL_N=50 d=25 MPC=1 MPC_H=25 MPC_K=25 MPC_BUDGET=50
# simulator ceiling under LeWM's rules: one process per episode; COST=l2|succ, MIN=0 (final step) | 1 (best step)
for o in $(seq 0 49); do OMP_NUM_THREADS=1 OFF=$o COST=succ MIN=0 python sim_ceiling_lewm.py > sim_succ_$o.txt & done; wait
# angle-supervised variant (state labels): train with ANGSUP=1 on top of the real-frame recipe
PIX=1 RESPX=48 PXGRAY=1 BGSUB=1 KP_LOGT=0 ADD_SIG=0.03 INV=1 ANGSUP=1 TAG=_px48gbgang python jepa_pusht.py kp_eqvrec 15000 0

# tables
python tools/summarize.py          # one line per run
python tools/kp_alloc.py           # agent / block keypoint allocation per checkpoint
python tools/failure_overlap.py    # per-episode failure overlap: simulator vs oracle vs recipe
KP_LOGT=0 python tools/pca_latents.py checkpoints/eqvrec_kp_sig03inv_s0.pt lat.npz && python tools/plot_pca3d.py lat.npz docs/pca3d_s0.png
```

Baselines: `python jepa_pusht.py {oracle,sg,ema,recon,sigreg,vicreg,emasig,ln,emaln,emaln_spec,sigproj}`; prefix `kp_` for the keypoint encoder. All options are documented at the top of `jepa_pusht.py`.

## 8. Layout

```
jepa_pusht.py         encoders (CNN / keypoint), predictor, all losses, training, CEM evaluation, probes
sim_ceiling.py        same open-loop CEM with the true simulator as the model
sim_ceiling_lewm.py   simulator ceiling under LeWM's rules, with a flat-L2 or success-shaped cost
prep_data.py          LeWM .h5 -> local_pusht/pusht_state.npz (states, actions, episode indices)
prep_frames.py        LeWM .h5 -> local_pusht/px48.npy (downsampled real frames, for PIX=1)
scripts/              train1.sh (train + eval one config), eval1.sh (eval a saved checkpoint)
tools/                summarize.py, kp_alloc.py, failure_overlap.py, pca_latents.py + plot_pca3d.py (latent PCA figure)
docs/                 figures
results/runs/         one JSON per run: config, success, training log, probes
checkpoints/          6 real-frame recipe checkpoints (eqvrec_kp_px48gbgeqrtd_s*.pt), 6 real-frame without the random teacher
                      (eqvrec_kp_px48gbg_s*.pt) and 6 render checkpoints (eqvrec_kp_sig03inv_s*.pt), seeds 0-5;
                      3 angle-supervised real-frame checkpoints (eqvrec_kp_px48gbgang_s0-2.pt, uses state labels)
results/sim/          simulator ceiling under LeWM's rules, per episode
results/episodes/     per-episode success for the diagnostic evaluations (sim_*.txt = simulator ceiling)
local_pusht/stable_worldmodel/   trimmed copy of the PushT env from stable-worldmodel (MIT, see its LICENSE)
```

## Acknowledgements

- PushT environment: [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) (MIT). A trimmed, PushT-only copy is vendored here under its license.
- Dataset and evaluation conventions: [LeWM](https://github.com/lucas-maes/le-wm). The dataset isn't redistributed here.
- SIGReg follows LeJEPA / LeWM. Keypoint encoders follow the spatial-softmax line of work (Levine et al. 2016; Jakab et al. 2018; Kulkarni et al. 2019, Transporter).

License: MIT (code in this repo, excluding `local_pusht/stable_worldmodel`, which keeps its own MIT notice).
