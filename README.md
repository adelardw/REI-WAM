# REI-WAM

**Context-Conditioned** · 100,000 updates completed · [Comparison plan](RESEARCH_PLAN.md) · [Action-Conditioned branch](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch)

## Architecture

1. **Observe.** Four RGB frames from each of two cameras and an instruction enter the visual path. All 12 V-JEPA 2.1 blocks use joined attention with frozen InternVL3-1B prefix keys and values. The rollout prefix uses text only. The visual encoder uses rank-16 LoRA.
2. **Forecast once.** The predictor reads 400 visual tokens and four robot-state tokens. Two transformer decoder layers produce 384-dimensional maps at offsets 2, 4, 6, 8 (10 × 10) and 16, 32, 64 (5 × 5). A projection to 768 dimensions supplies visual supervision against frozen video features.
3. **Act.** A two-block, 256-wide Action DiT reads the forecast by cross-attention and uses state and flow time. It reuses forecast keys and values across five Euler steps, generates eight 7D commands and executes five before replanning.

$$
C=E_{\theta}(X,KV_L),\qquad Z=P_{\phi}(C,S),\qquad v=D_{\psi}(x_\tau,\tau,Z,S).
$$

The forecast is fixed for the current observation, instruction and state. Different action noise can produce different commands with the same forecast. This model cannot compare consequences of alternative commands through its predictor.

## Evaluation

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

[Action 100k LIBERO-Plus snapshot](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch#libero-plus-progress-22-december-2026). Context has no completed LIBERO-Plus trials in this snapshot.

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

[Context-only intervals](results/transfer-100k/summary.csv) · [Per-task rates](results/transfer-100k/tasks.csv)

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

Context 100k succeeded under all three wordings on 98 of 160 matched starts. Of 146 starts solved with the original wording, 48 failed with at least one rewrite. The outcome changed across wordings on 57 starts. Five failed under every wording.

| Wording | Successes | SR | Gains vs original | Losses vs original | Paired change in pp (95% interval) |
|---|---:|---:|---:|---:|---:|
| Original | 146/160 | 91.25% | — | — | — |
| Rewrite 1 | 142/160 | 88.75% | 8 | 12 | −2.500 [−10.000, +3.125] |
| Rewrite 2 | 112/160 | 70.00% | 7 | 41 | −21.250 [−35.000, −9.375] |

We ran 480 rollouts with 16 seeded resets for each of ten familiar Spatial tasks. These differ from the 500 supplied Spatial starts above. Each rollout used five Euler steps, up to five commands per replan and a 220-command limit. We verified the checkpoint, prompts, noise seeds and the hash of both initial camera frames and robot state. Intervals resample ten tasks with replacement and retain all matched starts (50,000 draws, seed 2027). This tests sensitivity to wording while the goal stays fixed.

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

Context solved 171 of 200 starts with the original forecast. Replaying a forecast from another start of the same task reduced success to 98. Repeating the earliest map within each scale left only two successes. The interval for shuffling time includes zero.

| Forecast | Context SR | Gains | Losses | Change vs original in pp (95% interval) | [Action SR](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch#forecast-interventions-at-100k) |
|---|---:|---:|---:|---:|---:|
| Original | 85.5% | — | — | — | 90.0% |
| Permute time within each scale | 84.0% | 17 | 20 | −1.5 [−7.0, +3.5] | 88.0% |
| Repeat the first near and first far map | 1.0% | 0 | 169 | −84.5 [−89.5, −79.5] | 1.5% |
| Replay maps from the next start | 49.0% | 9 | 82 | −36.5 [−44.0, −29.0] | 53.0% |

We verified prompts, seeds and initial observation hashes for both policies and donor starts on RTX 5090. Each familiar task contributed its first five supplied starts. The sampler used five Euler steps and executed up to five commands per replan. Donor maps were replayed in order with the last held after exhaustion. Intervals use 50,000 paired bootstrap draws of ten tasks per suite, keeping starts together (NumPy seed 2027). Map replacement can disrupt scene information and shift the input distribution. These tests alone cannot establish accurate prediction of movement.

[Effects by suite](results/intervention-100k/effects.csv) · [Paired outcomes and donor hashes](results/intervention-100k/starts.csv)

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

[Checkpoint hashes and full precision metrics](results/context-conditioned/development.csv) · [Training and validation](recipes/train.py) · [Development protocol](recipes/evaluate.py)

| Step | Flow MSE | Visual MAE incl. far | Motion MSE | Total loss | Familiar dev SR |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.57252 | 0.38033 | 0.05953 | 1.01239 | 2/40 (5.0%) |
| 20,000 | 0.50096 | 0.33726 | 0.05955 | 3.22304 | 4/40 (10.0%) |
| 30,000 | 0.49421 | 0.25704 | 0.05825 | 2.65705 | 14/40 (35.0%) |
| 40,000 | 0.50092 | 0.24286 | 0.05777 | 2.56323 | 17/40 (42.5%) |
| 50,000 | 0.49061 | 0.23764 | 0.05762 | 2.51605 | 26/40 (65.0%) |
| 60,000 | 0.51984 | 0.23536 | 0.05754 | 2.52915 | 29/40 (72.5%) |
| 70,000 | 0.54234 | 0.23447 | 0.05756 | 2.54559 | 32/40 (80.0%) |
| 80,000 | 0.58940 | 0.23369 | 0.05753 | 2.58718 | 29/40 (72.5%) |
| 90,000 | 0.64251 | 0.23344 | 0.05750 | 2.63837 | 34/40 (85.0%) |
| 100,000 | 0.66152 | 0.23338 | 0.05747 | 2.65673 | 34/40 (85.0%) |

Development success covers one start per familiar task. The full familiar evaluation appears above. Earlier experiments in other result directories belong to their original architectures.

Offline validation uses 128 LIBERO-90 windows and averages 16 independent draws (seeds 2027–2042). Each draw samples one time and noise tensor per window. The five Euler steps apply only to generation. LIBERO-90 has therefore been used for monitoring.

$$
L=L_{flow}+\lambda(L_{near}+0.2L_{far,masked}+L_{motion}).
$$

The visual weight changed from 1 at 10k to approximately 6.86 at 20k. Compare individual loss components across calibration. From 50k through 100k, Flow MSE increased at every check. Familiar development success rose from 26/40 to 32/40 by 70k, fell to 29/40 at 80k and reached 34/40 at both 90k and 100k. At 100k, Spatial scored 9/10, Object 10/10, Goal 9/10 and Long 6/10. One start per task is insufficient to establish a reliable change in rollout performance. These metrics cover different tasks and measure different behavior.

The deployed snapshot is at `dada989`. Its original validation omitted distant targets and evaluated a fixed time grid. This table uses corrected offline replay. The branch now also corrects the single-draw validation path. Training updates are unchanged.

## Run the experiment

Start with an empty output directory. The run uses 100,000 AdamW updates, batch 48, two microbatches of 24 and BF16. The first 20,000 updates warm up the learning rates to 6e-5 for both LoRA and the heads. A cosine schedule decays both rates to 10% at step 100,000. FFmpeg and ffprobe are required.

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
export OUT="$PWD/runs/context-conditioned"
export BUDGET=multiscale-full-48 PROTOCOL=openpi MICRO=24 DEVICE=cuda
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m recipes.prepare --download --root "$ROOT" --out "$PREPARED"
python -m pytest -q
bash recipes/run.sh
~~~

Optimizer state is saved after the first update, at calibration and every 250 steps. Reuse this run directory for a compatible resume. The launcher checks the frozen backbones, data and settings before training.

The deployed training loop ran the development checks. The launcher above also requests full and language evaluations after training. To reproduce the corrected table on CUDA, use a fresh replay directory with the original validation frames and checkpoints.

~~~bash
python -m recipes.replay "$OUT" "$ASSETS" "$ROOT" "$PREPARED" "$OUT/replay"
~~~
