# REI-WAM

**Multiscale forecast experiment** · 10,805,384 trainable parameters · [Training](#run-the-experiment) · [Evaluation](#evaluation)

Can the robot choose a better first movement when it predicts where the scene will be in 3.2 seconds? REI-WAM observes four RGB frames from each of two cameras, four robot states and a language instruction. A shared Predictor forecasts seven feature maps of the external view. A flow-matching Action DiT uses those maps to refine eight commands and executes five before the next observation.

**Training from scratch** · All REI-WAM adapters, the Predictor and the Action DiT start from their own initialization. V-JEPA and InternVL keep their frozen pretrained weights. The [earlier dual-camera policy](results/forecast-dual/README.md) reached **68.1% (1,362/2,000)**. Its weights and optimizer are excluded from this run. At 80k updates the new policy reached **82.15% (1,643/2,000)** on the [full evaluation](#full-openpi-evaluation).

## Architecture

![REI-WAM dual-camera observations, InternVL instruction keys and values, four near and three far maps, and Action DiT](docs/architecture.svg)

[Instruction reader](rei_wam/internvl.py) · [Video encoder](rei_wam/video.py) · [Predictor and Action DiT](rei_wam/forecast.py) · [Training loop](recipes/train.py)

### What the instruction reader sees

Every example supplies the instruction followed by a newline. In each batch of 24, **21** have text alone at the VLM input. The other **3** place the latest external frame before the same text as one 448 × 448 tile. Both cameras always go through V-JEPA. The frozen [InternVL3-1B-hf](https://huggingface.co/OpenGVLab/InternVL3-1B-hf) adds 938,193,024 resident parameters during training. Only text-only K/V are reused across observations. Image-conditioned K/V are recomputed for the current observation.

For block $j$ in each video stream, the instruction K/V come from language layer $2j$ (one-based). Each of the two KV heads is repeated six times. The reader keeps only the instruction positions. After an image prefix of length $p$, it removes the constant shift from the already rotated keys using $R(-p)$ in FP32. Values retain the original contextual features. No image tokens enter Joined Attention directly. Video queries and keys retain V-JEPA's native rotary positions. The mask excludes text padding.

$$
\mathrm{Attn}_j=\mathrm{softmax}\left(
\frac{Q_j^v[K_{2j}^{L};K_j^v]^\top}{\sqrt{64}}+M
\right)[V_{2j}^{L};V_j^v].
$$

For optional text generation, use the same frozen model with a separate chat call. Generated tokens never enter the control path. With the default flag there is no decoding.

~~~python
from rei_wam.internvl import InstructionReader

reader = InstructionReader("assets/internvl3-1b", "cuda")
prefix, _ = reader.observe(instruction, generate_text=False)
# rgb is one current uint8 RGB image with shape [1, height, width, 3].
prefix_with_image, answer = reader.observe(instruction, rgb, generate_text=True)
~~~

### What the Predictor forecasts

Four frames at 20 Hz span 0.15 seconds from the first to the latest observation. V-JEPA packs adjacent frames into two temporal groups of 100 patches per camera. At reset, the history repeats the first frame. The Predictor reads both views and state history through two shared decoder layers. Near and far queries use separate passes through these layers, cached once per decision.

| Last frame $h$ | Target frame pair | Spatial grid | Available noisy commands |
|---|---|---|---|
| 2, 4, 6, 8 | $(t+h-1,t+h)$ | 10 × 10 | First $h$ |
| 16, 32, 64 | $(t+h-1,t+h)$ | 5 × 5 | All eight |

Each distant target averages 2 × 2 neighboring patches of a frozen V-JEPA map. The temporal position is $1+h/2$ in tubelet units. The final horizon is 3.2 seconds out. It forecasts a likely continuation beyond the 0.4-second command chunk. No later actions are supplied.

$$
X_\tau=(1-\tau)\epsilon+\tau A^*,\qquad \epsilon\sim\mathcal N(0,I),\quad m=\min(h,8).
$$

$$
Z_{\tau,h}=W_{\rm out}\mathrm{LN}\left(H_h+\tau\,\mathrm{MHA}(\mathrm{LN}(H_h),E_{1:m},E_{1:m})\right).
$$

$E$ embeds the current noisy actions, their positions and flow time. At $\tau=0$ the forecast is independent of the sampled noise. The first DiT block reads one near map per action pair. The second reads all 400 near tokens and adds a separately normalized attention read over 75 far tokens, scaled by $\tanh(g)$. The scalar $g$ starts at zero so the expert starts with the near maps alone. Both blocks share visual K/V projections. State, noisy actions and time also enter the expert. All camera and language information reaches it through the forecasts.

## Joint objective

Frozen V-JEPA independently encodes future pairs without LoRA or text. Only the loss sees the actual future. The near loss uses map MAE and MSE of consecutive map differences. The distant term averages the valid horizons $F_i$ for each example. An empty set contributes zero. Episode length and validity masks never enter the policy.

$$
D_i=\mathrm{MAE}(Z_i^n,Y_i^n)+\mathrm{MSE}(\Delta Z_i^n,\Delta Y_i^n)
+\frac{0.2}{\max(1,|F_i|)}\sum_{h\in F_i}\mathrm{MAE}(Z_{i,h},Y_{i,h}).
$$

$$
L=\frac{1}{24}\sum_{i=1}^{24}\mathrm{MSE}(v_i,A_i^*-\epsilon_i)+\frac{\lambda}{26}\sum_{i=1}^{26}D_i.
$$

Flow time is continuous and uniform. Two extra clean forecasts use demonstration actions at $\tau=1$ for visual supervision only. Flow gradients reach the Predictor and video LoRA. The visual weight starts at 1. At step 600 the trainer calibrates it once on eight training batches using the ratio of AdamW-preconditioned gradient norms for LoRA and Predictor.

## Data

| Training suite | Episodes | Eligible windows | Maximum commands |
|---|---:|---:|---:|
| Spatial | 432 | 49,514 | 220 |
| Object | 454 | 63,352 | 280 |
| Goal | 428 | 48,614 | 300 |
| Long (LIBERO-10) | 379 | 98,437 | 520 |
| Total | 1,693 | 259,917 | |

The uniform sampler draws from complete eight-action windows. Each history pads at its own episode boundary. The two cameras have separate video shard boundaries. The [pinned LeRobot export](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179) uses 1 for an open gripper. The simulator uses −1. State and action standardization uses the training frames only.

The Goal wrist stream lost frame 10,053 under the tested AV1 decoder. The loader verifies the exact timestamp gap before inserting an unused slot. Training excludes the four histories containing that slot, including on decoders that can read the original frame.

### Matched instructions

[Pair selection](recipes/matching.py) finds mutual nearest neighbors with different goals within each training suite. It compares both starting images and the initial end-effector pose, then checks that the first five expert commands and wrist turns before closing differ. The scenes are similar, with no claim of identical simulator state.

Every fourth update replaces two uniform samples with one such pair. The two examples share noise and flow time and each retains its own real instruction, observations and commands. Both use text-only prefill. The remaining windows are sampled normally. The pinned training data yielded 287 pairs across 373 episodes. The available target counts at +16, +32 and +64 are 246,373, 219,289 and 165,113.

## Evaluation

### Matched familiar tasks

The primary comparison uses **100k updates and five Euler steps**. Each checkpoint executes up to five commands per replan in both sampling modes. Suite values are success percentages across 500 trials each. These tasks were seen during training.

| Recipe / Euler steps | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| Action 80k / 5 | 92.0 | 94.4 | 78.8 | 63.4 | 1643/2000 (82.15%) |
| Action 80k / 1 | 92.2 | 94.8 | 88.4 | 62.8 | 1691/2000 (84.55%) |
| Action 100k / 5 | 94.4 | 99.4 | 93.2 | 70.0 | 1785/2000 (89.25%) |
| Action 100k / 1 | 97.4 | 99.6 | 91.6 | 72.4 | 1805/2000 (90.25%) |
| Context 100k / 5 | 90.4 | 98.4 | 86.6 | 65.4 | 1704/2000 (85.20%) |

| First vs second | First only | Second only | Difference (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| Action 100k / 5 vs Context 100k / 5 | 210 | 129 | +4.05 | [+1.70, +6.60] |
| Action 100k / 1 vs Action 100k / 5 | 139 | 119 | +1.00 | [-0.40, +2.45] |
| Action 80k / 1 vs Action 80k / 5 | 214 | 166 | +2.40 | [-1.15, +6.00] |
| Action 100k / 5 vs Action 80k / 5 | 253 | 111 | +7.10 | [+3.50, +10.65] |

Action succeeded on 81 more starts overall. Both recipes performed best on Object and struggled most on Long. The largest paired gap was on Goal (6.6 points). The next comparison is transfer to new instructions.

**Published results, separate evaluations.** [JEPA-WAM, Table 1](https://arxiv.org/html/2608.09381v1) reports 96.7% and [Fast-WAM](https://arxiv.org/html/2603.16666v1) reports 97.6% on the four familiar suites. Fast-WAM trained for 20k steps. Training data processing, simulator settings and exact starts have not been matched across papers. Neither baseline was rerun here.

[Paired starts and outcomes](results/familiar-100k/paired.csv) · [Checkpoint hashes](results/familiar-100k/checkpoints.csv)

Each pair matches the supplied start index, instruction, noise seed, initial camera and robot-state hash, and command limit (220/280/300/520). Intervals resample ten tasks per suite with replacement, keeping all 50 starts together (50,000 draws, NumPy seed 2027). They measure task uncertainty for one training run per recipe. Action used RTX 4090, Context used RTX 4090 for 22 starts and RTX 5090 for 1,978. Training batches (24 vs 48), schedules, regularization and predictor interfaces differ. This comparison cannot isolate the effect of conditioning on actions. LIBERO-90 transfer remains under evaluation.

[Corrected offline validation](results/familiar-100k/corrected.csv) averages 16 random time and noise draws over 128 LIBERO-90 windows and includes distant targets. At 100k, Flow MSE was 0.57893 and total loss was 2.93579. LIBERO-90 informed monitoring.

This run used InternVL3-1B for instruction prefill, two camera streams in V-JEPA and an action-conditioned predictor with near and far forecasts. Both checkpoints come from the same training run. These scores measure execution on familiar tasks.

### Full OpenPI evaluation

Each of the 40 tasks used 50 supplied initial states. The policy generated eight commands with five Euler steps and executed up to five commands before replanning. Success was measured by the simulator.

| Checkpoint | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| 80k | 460/500 (92.0%) | 472/500 (94.4%) | 394/500 (78.8%) | 317/500 (63.4%) | **1,643/2,000 (82.15%)** |

[Episode outcomes](results/multiscale/openpi-80000.csv) · [Protocol and checkpoint hash](results/multiscale/openpi-80000.json)

### Paired development check at 100k

This smaller macOS evaluation used one fresh reset per task. The two runs matched on the instruction, noise seed and initial camera and robot state hashes. The number of executed commands per decision stayed fixed at five.

| Euler steps | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| 1 | 10/10 | 10/10 | 9/10 | 8/10 | **37/40 (92.5%)** |
| 5 | 10/10 | 10/10 | 8/10 | 6/10 | **34/40 (85.0%)** |

Three starts succeeded only with one Euler step and none only with five. The sample is too small to establish an advantage (two-sided exact McNemar p = 0.25). The different start sets prevent a direct comparison with the full 80k score.

[Paired outcomes](results/multiscale/dev-100000.csv) · [Checkpoint hash and counts](results/multiscale/dev-100000.json)

The archived multiscale validation loss used five fixed flow times and omitted the far-horizon term from the total. We exclude it from training-loss comparisons. These rollout scores use simulator outcomes independently of the loss calculation.

**Rollout videos** · Pending. Each clip will identify the instruction, task and start.

## Run the experiment

Start with an empty output directory. The run uses 100,000 AdamW updates, batch 24, two microbatches of 12 and BF16. The first 600 updates warm up the learning rates to 1e-4 for LoRA and 2.2e-4 for the heads. A cosine schedule decays both rates to 10% at step 100,000. FFmpeg and ffprobe are required.

~~~bash
python -m pip install -r requirements-recipes.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git assets/libero-sim
git -C assets/libero-sim checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git clone https://github.com/facebookresearch/vjepa2.git assets/vjepa2
git -C assets/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
hf download mnmly/vjepa2.1-vit-base-384 model.safetensors \
  --revision ee3ee8b2a67ed07ca2aa0eb1b95593e1bc16613d --local-dir assets/vision
hf download OpenGVLab/InternVL3-1B-hf \
  --revision 014c0583a0d4bedf29fbe2dbff4f865eb998e171 --local-dir assets/internvl3-1b
export ROOT="$PWD/data" PREPARED="$PWD/prepared" ASSETS="$PWD/assets"
unset PARENT
export OUT="$PWD/runs/multiscale-scratch"
export BUDGET=multiscale-scratch PROTOCOL=openpi MICRO=12 DEVICE=cuda
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m recipes.prepare --download --root "$ROOT" --out "$PREPARED"
python -m pytest -q
bash recipes/run.sh
~~~

Optimizer state is saved after the first update, at calibration and every 250 steps. Reuse this run directory for a compatible resume. The launcher checks the frozen backbones, data and settings before training.
