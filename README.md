# REI-WAM

**Action-Conditioned · Multiscale forecast experiment** · 10,805,384 trainable parameters · [Training](#run-the-experiment) · [Evaluation](#evaluation)

Can the robot choose a better first movement when it predicts where the scene will be in 3.2 seconds? REI-WAM observes four RGB frames from each of two cameras, four robot states and a language instruction. A shared Predictor forecasts seven feature maps of the external view. A flow-matching Action DiT uses those maps to refine eight commands and executes five before the next observation.

**Training from scratch** · All REI-WAM adapters, the Predictor and the Action DiT start from their own initialization. V-JEPA and InternVL keep their frozen pretrained weights. The [earlier dual-camera policy](results/forecast-dual/README.md) reached **68.1% (1,362/2,000)**. Its weights and optimizer are excluded from this run. At 100k updates the new policy reached **89.25% (1,785/2,000)** on [familiar tasks](#matched-familiar-tasks) and **16.00% (720/4,500)** on [LIBERO-90](#paired-libero-90-transfer) with five Euler steps.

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

[Context-Conditioned results and corrected losses](https://github.com/adelardw/REI-WAM/tree/experiment/context-conditioned) · [Action input control, deferred](https://github.com/adelardw/REI-WAM/tree/experiment/action-input-control)

### Matched LIBERO results at 100k

Each policy used five Euler steps and executed five commands before replanning. The four familiar suites each contain ten training tasks with 50 supplied initial states per task. All 2,000 starts matched across policies on instruction, task, start index, seed, command limit and a hash of both initial camera images and robot state.

| Policy | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| [Action](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch) | 472/500 (94.4%) | 497/500 (99.4%) | 466/500 (93.2%) | 350/500 (70.0%) | **1,785/2,000 (89.25%)** |
| [Context](https://github.com/adelardw/REI-WAM/tree/experiment/context-conditioned) | 452/500 (90.4%) | 492/500 (98.4%) | 433/500 (86.6%) | 327/500 (65.4%) | **1,704/2,000 (85.20%)** |
| [Direct](https://github.com/adelardw/REI-WAM/tree/experiment/dual-visual-kv-100k) | 427/500 (85.4%) | 449/500 (89.8%) | 366/500 (73.2%) | 208/500 (41.6%) | **1,450/2,000 (72.50%)** |

| First vs second | First only | Second only | Success difference in percentage points (95% interval) |
|---|---:|---:|---:|
| Action vs Context | 210 | 129 | +4.05 [+1.70, +6.60] |
| Action vs Direct | 417 | 82 | +16.75 [+12.75, +20.90] |
| Context vs Direct | 390 | 136 | +12.70 [+8.50, +17.20] |

The largest Action–Direct gap was on Long (28.4 points). We resampled ten tasks with replacement within each suite, keeping all paired starts together (50,000 draws, NumPy seed 2027, percentile intervals). These intervals capture task sampling uncertainty for one training run per policy. They do not measure variation across training seeds.

All three policies forecast future features. Direct uses future queries in V-JEPA. Context uses a separate Predictor with a fixed forecast per observation. Action updates its forecast as the action sample changes. Trainable parameter counts, input paths, batch sizes and learning-rate schedules differ across runs. These results compare complete recipes and cannot isolate the effect of conditioning on actions or adding a Predictor.

[All paired starts](results/comparison-100k/paired.csv) · [Success counts by task](results/comparison-100k/tasks.csv) · [Paired differences](results/comparison-100k/effects.csv) · [Checkpoint hashes](results/comparison-100k/checkpoints.csv)

### LIBERO-Plus progress, 22 December 2026

Action 100k used one supplied start per task from [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), the benchmark instruction, five Euler steps and five executed commands per replan. The seed is 7 plus the zero-based task index within each suite. Command limits are 220, 280, 300 and 520 respectively.

| Suite | Completed | Successes | SR on completed trials | Status |
|---|---:|---:|---:|---|
| Spatial | 2,402/2,402 | 1,471 | 61.24% | Complete |
| Object | 2,518/2,518 | 1,366 | 54.25% | Complete |
| Goal | 1,682/2,591 | 466 | 27.71% | Partial |
| Long | 0/2,519 | — | — | Pending |

[All 6,602 completed episodes in this snapshot](results/plus-100k/snapshot.csv). Tasks run in suite order. The partial Goal sample can be biased by task ordering. We withhold the overall score until all 10,030 trials finish.

### Paired LIBERO-90 transfer

**Action 100k led by 2.67 percentage points on the 87 tasks with unseen instruction strings.** It succeeded on 248 starts where Context failed and failed on 132 starts where Context succeeded. Both policies struggled to transfer. Action had no successes on 60 of 90 tasks and Context on 63.

| Instruction overlap | Action 80k | Action 100k | Context 100k | Action 100k − Context 100k (pp, 95% interval) |
|---|---:|---:|---:|---:|
| Unseen, 87 tasks | 564/4350 (12.97%) | 650/4350 (14.94%) | 534/4350 (12.28%) | +2.67 [+0.69, +5.17] |
| Reused, 3 tasks | 90/150 (60.00%) | 70/150 (46.67%) | 75/150 (50.00%) | −3.33 [−12.00, +4.00] |
| All 90 tasks | 654/4500 (14.53%) | 720/4500 (16.00%) | 609/4500 (13.53%) | +2.47 [+0.53, +4.91] |

From 80k to 100k, Action gained 1.98 points on unseen wording (200 gains, 114 losses, 95% interval +0.57 to +3.56). Across all 90 tasks the change was +1.47 points (206 gains, 140 losses, −0.16 to +3.16). The three reused-wording tasks cover only two strings. The unseen subset covers 72 strings. Scene and task difficulty differ across subsets.

All 90 task IDs were held out of policy training. LIBERO-90 supplied offline validation windows during development. For each task we matched 50 supplied initial states, both initial cameras and robot state by hash, instruction, noise seed, five Euler steps, five executed commands per replan and a 400-command limit. Action ran on RTX 4090 and Context on RTX 5090. Intervals use the 2.5th and 97.5th percentiles of 50,000 paired task bootstrap draws within each subset (NumPy seed 2027). All 50 starts stay together. The results compare two training recipes with one seed each.

[Paired starts](results/paired-transfer/starts.csv) · [Task scores and prompts](results/paired-transfer/tasks.csv) · [Paired effects](results/paired-transfer/effects.csv) · [Action manifest](results/paired-transfer/action.json) · [Context manifest](results/paired-transfer/context.json)

### Matched familiar tasks

The primary comparison uses **100k updates and five Euler steps**. Each checkpoint executes up to five commands per replan in both sampling modes. Suite values are success percentages across 500 trials each. These tasks were seen during training.

| Recipe / Euler steps | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| Action 80k / 5 | 92.0 | 94.4 | 78.8 | 63.4 | 1643/2000 (82.15%) |
| Action 80k / 1 | 92.2 | 94.8 | 88.4 | 62.8 | 1691/2000 (84.55%) |
| Action 100k / 5 | 94.4 | 99.4 | 93.2 | 70.0 | 1785/2000 (89.25%) |
| Action 100k / 1 | 97.4 | 99.6 | 91.6 | 72.4 | 1805/2000 (90.25%) |
| Context 100k / 5 | 90.4 | 98.4 | 86.6 | 65.4 | 1704/2000 (85.20%) |
| Context 100k / 1 | 96.0 | 99.4 | 89.6 | 79.8 | 1824/2000 (91.20%) |

| First vs second | First only | Second only | Difference (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| Action 100k / 5 vs Context 100k / 5 | 210 | 129 | +4.05 | [+1.70, +6.60] |
| Action 100k / 1 vs Action 100k / 5 | 139 | 119 | +1.00 | [-0.40, +2.45] |
| Action 80k / 1 vs Action 80k / 5 | 214 | 166 | +2.40 | [-1.15, +6.00] |
| Action 100k / 5 vs Action 80k / 5 | 253 | 111 | +7.10 | [+3.50, +10.65] |
| Context 100k / 1 vs Context 100k / 5 | 222 | 102 | +6.00 | [+3.65, +8.40] |
| Action 100k / 1 vs Context 100k / 1 | 116 | 135 | −0.95 | [−3.00, +1.15] |

With five steps, Action 100k succeeded on 81 more starts than Context 100k. With one step, Context 100k had the highest observed familiar success, but the paired interval against Action included zero. Context gained most on Long when switching to one step (+14.4 points). Transfer testing used five steps only.

**Published results, separate evaluations.** [JEPA-WAM, Table 1](https://arxiv.org/html/2608.09381v1) reports 96.7% and [Fast-WAM](https://arxiv.org/html/2603.16666v1) reports 97.6% on the four familiar suites. Fast-WAM trained for 20k steps. Training data processing, simulator settings and exact starts have not been matched across papers. Neither baseline was rerun here.

[Paired starts and outcomes](results/familiar-100k/paired.csv) · [Checkpoint hashes](results/familiar-100k/checkpoints.csv) · [Paired effects](results/familiar-100k/effects.csv)

Each pair matches the supplied start index, instruction, noise seed, initial camera and robot-state hash, and command limit (220/280/300/520). Intervals resample ten tasks per suite with replacement, keeping all 50 starts together (50,000 draws, NumPy seed 2027). They measure task uncertainty for one training run per recipe. Action used RTX 4090. Context used RTX 4090 for 22 five-step starts and RTX 5090 for the other 1,978 and all 2,000 one-step starts. Training batches (24 vs 48), schedules, regularization and predictor interfaces differ. This comparison cannot isolate the effect of conditioning on actions.

### Spatial instruction rewrites

**Action 100k succeeded with all three wordings on 133 of 160 starts (83.125%).** Of 149 starts solved with the original wording, 16 failed with at least one rewrite. The outcome changed across wordings on 24 starts. Three starts failed with every wording.

| Wording | Successes | SR | Gains vs original | Losses vs original | Paired change in pp (95% interval) |
|---|---:|---:|---:|---:|---:|
| Original | 149/160 | 93.125% | — | — | — |
| Rewrite 1 | 152/160 | 95.000% | 7 | 4 | +1.875 [−0.625, +5.000] |
| Rewrite 2 | 143/160 | 89.375% | 7 | 13 | −3.750 [−11.250, +2.500] |

We ran 480 rollouts on an RTX 5090 using 16 seeded resets for each of the ten familiar Spatial tasks, five Euler steps, five commands per replan and a 220-command limit. These starts differ from the 500 supplied Spatial starts above. The three trials per start shared both initial camera frames, robot state and action noise seed. We checked their hashes, checkpoint and exact prompts. Intervals resample ten tasks with replacement and retain all matched starts (50,000 draws, seed 2027). Both rewrite intervals include zero. The test measures sensitivity to two fixed paraphrases. It cannot establish that the policy would follow a different goal in the same scene.

[Scores](results/language-100k/summary.csv) · [Paired changes](results/language-100k/effects.csv) · [Prompts by task](results/language-100k/tasks.csv) · [Start outcomes](results/language-100k/starts.csv) · [Protocol and hashes](results/language-100k/protocol.json)

#### Matched wording comparison

**Action solved all three wordings on 133/160 starts (83.125%) and Context on 98/160 (61.25%).** We require success on the same initial state for all three prompts. The original wording gave similar results. The larger differences emerged on the rewrites.

| Condition | Action 100k | Context 100k | Action only | Context only | Action − Context in pp (95% interval) |
|---|---:|---:|---:|---:|---:|
| Original | 149/160 | 146/160 | 12 | 9 | +1.875 [−4.375, +6.875] |
| Rewrite 1 | 152/160 | 142/160 | 15 | 5 | +6.250 [+1.875, +11.250] |
| Rewrite 2 | 143/160 | 112/160 | 41 | 10 | +19.375 [+5.625, +35.000] |
| All three | 133/160 | 98/160 | 48 | 13 | +21.875 [+8.750, +37.500] |

On the task with the bowl next to the plate, Context dropped from 14/16 to 3/16 on rewrite 2. Action went from 14/16 to 15/16. Across tasks, the second rewrite widened the Action advantage by 17.5 points relative to the original (95% paired task interval +0.625 to +35.000).

Both checkpoints used the same RTX 5090, instructions, start hashes, noise seeds and command limits. Intervals retain the complete three-prompt group across both policies when resampling tasks. Only ten tasks, two fixed rewrites per task and one training seed per recipe were tested. Other training differences prevent attributing the result to the predictor alone.

[Model differences](results/language-100k/paired-models.csv) · [Change relative to original](results/language-100k/sensitivity.csv)

### Forecast interventions at 100k

Action succeeded on 180/200 starts with its original maps. Repeating the earliest map within each scale reduced success to 3/200. Substitution from another start of the same task also hurt. The effect of permuting time within scales was much smaller and its interval included zero.

| Forecast supplied to the expert | Successes | SR | Gains | Losses | Change vs original in pp (95% interval) |
|---|---:|---:|---:|---:|---:|
| Original | 180/200 | 90.0% | — | — | — |
| Permute time within each scale | 176/200 | 88.0% | 9 | 13 | −2.0 [−6.5, +2.0] |
| Repeat the first near and first far map | 3/200 | 1.5% | 0 | 177 | −88.5 [−92.5, −84.0] |
| Replay maps from the next start | 106/200 | 53.0% | 2 | 76 | −37.0 [−44.5, −29.5] |

On RTX 5090 we used the first five supplied starts per familiar task, five Euler steps and five commands per replan. We checked checkpoint, prompts, seeds and initial observation hashes. The donor had the same task and next start index. We replayed its maps in order, reusing the last when exhausted. Intervals use 50,000 paired bootstrap draws of ten tasks per suite, keeping starts together (NumPy seed 2027).

These interventions show that the expert depends on the forecast representation. They also disrupt its distribution. Repeating maps removes information from multiple horizons, and donor maps change scene details and action context. Neither operation isolates the accuracy of predicted movement.

[Intervention effects by suite](results/intervention-100k/effects.csv) · [Paired outcomes and donor hashes](results/intervention-100k/starts.csv)

### Does the forecast distinguish opposite actions?

We restored one supplied start per familiar task twice, commanded horizontal motion of −0.6 or +0.6 for eight steps with the gripper open, then held zero motion for 56 steps. The simulator used −1 for the open gripper. The predictor received the corresponding standardized export commands. We verified identical starting hashes, seeds, instructions, copy errors and outcome separations across both models on RTX 5090. Only the corrected open-gripper probe is included.

| Forecast | Matching future MAE | Opposite future MAE | Opposite minus matching |
|---|---:|---:|---:|
| Action, clean commands (τ = 1) | 0.134082 | 0.134100 | +0.000018 |
| Action, noisy commands (τ = 0.5) | 0.134110 | 0.134116 | +0.000006 |
| Action, gate closed (τ = 0) | 0.134130 | 0.134130 | 0 |
| Context, fixed forecast | 0.138382 | 0.138382 | 0 |

We averaged feature MAE equally over seven horizons, both directions and 40 tasks. At the clean endpoint, Action favored the correct assignment on 38/40 tasks. Its mean advantage was only 0.000018 (95% task bootstrap interval 0.000014–0.000022), compared with 0.07556 between the realized outcomes. Repeating the last observed frame through the target encoder gave **0.06839 MAE**, lower than either model. This narrow reset-time test shows weak action sensitivity and poor absolute accuracy. It cannot establish useful counterfactual planning or explain the rollout advantage. A single Euler step evaluates the field only at τ = 0.

[Near and far errors by flow time](results/probes-100k/dynamics.csv) · [Per-task and per-direction errors](results/probes-100k/dynamics-detail.csv)

### Policy latency at batch one

| Model | Median / p95, one step (ms) | Median / p95, five steps (ms) | Policy parameters | Trainable |
|---|---:|---:|---:|---:|
| Action | 19.77 / 23.54 | 31.85 / 37.13 | 97,042,568 | 10,805,384 |
| Context | 19.34 / 23.35 | 28.24 / 31.75 | 95,856,392 | 9,619,208 |

Each setting used 10 warmups and 100 synchronized calls on the same initial input on a shared RTX 5090. These measurements exclude text prefill and simulator time. Counts exclude the separate frozen InternVL reader. Peak allocation includes resident tensors in the evaluation process. Concurrent workloads limit speed comparisons.

[Timing and peak allocation](results/probes-100k/latency.csv) · [Individual calls](results/probes-100k/calls.csv)

### Development and corrected validation

[Corrected offline validation](results/familiar-100k/corrected.csv) averages 16 random time and noise draws over 128 LIBERO-90 windows and includes distant targets. From 50k to 100k, validation Flow MSE rose from 0.46640 to 0.57893 and total loss from 2.84169 to 2.93579. Visual MAE including distant targets fell from 0.22393 to 0.22184. The increase in offline flow error coexisted with higher rollout success from 80k to 100k. LIBERO-90 informed monitoring.

This run used InternVL3-1B for instruction prefill, two camera streams in V-JEPA and an action-conditioned predictor with near and far forecasts. Both checkpoints come from the same training run. These scores measure execution on familiar tasks.

### Full OpenPI evaluation

Each of the 40 tasks used 50 supplied initial states. The policy generated eight commands with five Euler steps and executed up to five commands before replanning. Success was measured by the simulator.

| Checkpoint | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| 100k | 472/500 (94.4%) | 497/500 (99.4%) | 466/500 (93.2%) | 350/500 (70.0%) | **1,785/2,000 (89.25%)** |
| 80k | 460/500 (92.0%) | 472/500 (94.4%) | 394/500 (78.8%) | 317/500 (63.4%) | **1,643/2,000 (82.15%)** |

[100k and 80k outcomes](results/familiar-100k/paired.csv) · [80k episode details](results/multiscale/openpi-80000.csv) · [Protocol and checkpoint hash](results/multiscale/openpi-80000.json)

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
