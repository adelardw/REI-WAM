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

### LIBERO-90 transfer at 100k

Context achieved **12.28% on the 87 tasks with unseen instruction strings**, the primary transfer subset. On the four familiar suites it achieved 85.20% with the same five-step sampler. Across LIBERO-90 it had zero successes on 63 of 90 tasks. This limits the evidence for transfer despite strong performance on familiar Object tasks.

| Instruction overlap with training | Tasks | Distinct strings | Successes / starts | SR | 95% task interval |
|---|---:|---:|---:|---:|---:|
| Unseen wording | 87 | 72 | 534 / 4,350 | 12.28% | 7.03–18.09% |
| Reused wording | 3 | 2 | 75 / 150 | 50.00% | 0–100% |
| All | 90 | 74 | 609 / 4,500 | 13.53% | 8.07–19.56% |

All 90 task IDs were held out of policy training. Exact string overlap classifies instructions. Different scenes can share wording. The three tasks with reused wording are too few to attribute the difference to language. LIBERO-90 supplied offline validation windows during development, so this is a monitored transfer benchmark.

We used an RTX 5090, all 50 supplied initial states per task, five Euler steps, up to five commands per replan and a 400-command limit. Success requires the simulator's task predicate. Each interval uses the 2.5th and 97.5th percentiles of 50,000 bootstrap samples of tasks within that row, retaining all starts per task (NumPy seed 2027). This measures task variation for one training seed. The published familiar-suite scores below cover different tasks. A paired transfer comparison requires both complete cohorts.

[Summary](results/transfer-100k/summary.csv) · [Task scores and prompts](results/transfer-100k/tasks.csv) · [Start hashes, seeds and outcomes](results/transfer-100k/starts.csv) · [Checkpoint and protocol](results/transfer-100k/manifest.json)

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

Action succeeded on 81 more starts overall. Both recipes performed best on Object and struggled most on Long. The largest paired gap was on Goal (6.6 points).

**Published results, separate evaluations.** [JEPA-WAM, Table 1](https://arxiv.org/html/2608.09381v1) reports 96.7% and [Fast-WAM](https://arxiv.org/html/2603.16666v1) reports 97.6% on the four familiar suites. Fast-WAM trained for 20k steps. Training data processing, simulator settings and exact starts have not been matched across papers. Neither baseline was rerun here.

[Paired starts and outcomes](results/familiar-100k/paired.csv) · [Checkpoint hashes](results/familiar-100k/checkpoints.csv)

Each pair matches the supplied start index, instruction, noise seed, initial camera and robot-state hash, and command limit (220/280/300/520). Intervals resample ten tasks per suite with replacement, keeping all 50 starts together (50,000 draws, NumPy seed 2027). They measure task uncertainty for one training run per recipe. Action used RTX 4090, Context used RTX 4090 for 22 starts and RTX 5090 for 1,978. Training batches (24 vs 48), schedules, regularization and predictor interfaces differ. This comparison cannot isolate the effect of conditioning on actions.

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
