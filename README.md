# REI-WAM

**One policy for 40 LIBERO tasks** · 10,805,383 trainable parameters · [Training](#run-the-experiment) · [Benchmarks](#evaluation) · [Earlier policy](HISTORY.md)

REI-WAM uses a language instruction, four observations from each of two cameras and four robot states. It updates a forecast of the next eight frames as it refines eight actions. The action expert reads the entire forecast. The wrist camera supplies context for grasping. The forecast target is the external camera.

**LIBERO · 68.1% success (1,362/2,000)** at the preselected 50,000-update checkpoint. One policy trained on 1,693 demonstrations across all 40 tasks. Each task was evaluated on 50 benchmark initializations using its original instruction.

![LIBERO success at 50k updates, including all 40 task scores](results/forecast-dual/benchmark.png)

[Results and diagnostics](results/forecast-dual/README.md) · [2,000 rollouts](results/forecast-dual/rollouts.csv) · [Task scores](results/forecast-dual/tasks.csv) · [Earlier single-camera experiments](HISTORY.md#training-results)

## Architecture

~~~mermaid
flowchart TD
    T["Instruction"] --> Q["Frozen Qwen2.5 0.5B · one prefill"]
    Q -->|"K/V from layers 2, 4, …, 24"| V
    A["External camera · 4 frames"] --> V
    W["Wrist camera · 4 frames"] --> V
    V["Shared V-JEPA 2.1 ViT-B/16 · 12 blocks<br/>Joined Attention · QKV LoRA rank 16"] -->|"200 tokens per view"| P
    S["State history · 4 × 8"] --> P
    P["Predictor · two decoder blocks<br/>400 queries × 384 channels"] -->|"Cached H"| R
    X["Noisy actions · 8 × 7<br/>Flow time τ"] --> R
    R["Action prefix attention · residual scaled by τ"] --> Z["Four future maps · 100 × 768 each"]
    Z -->|"Paired map, then all maps"| D["Action DiT · two blocks"]
    S --> D
    X --> D
    D -->|"Velocity · 8 × 7"| E["Euler update"]
    E -->|"Repeat until five steps"| X
    E -->|"Execute five commands"| O["Observe again"]
    classDef vision fill:#fff4ea,stroke:#da8c4a,color:#172133
    classDef language fill:#eef3ff,stroke:#6488d1,color:#172133
    classDef action fill:#eaf8ef,stroke:#51a574,color:#172133
    class A,W,V,P,R,Z vision
    class T,Q language
    class S,X,D,E,O action
~~~

[Video encoder](rei_wam/video.py) · [Forecast and expert](rei_wam/forecast.py) · [Training loop](recipes/train.py)

For each view and each video block $j$, the queries are visual. The prefix uses frozen Qwen keys and values from layer $2j$ with one-based indexing. Each of the two text KV heads is repeated six times. The video stream keeps native rotary positions. The cached text keys already include their rotation. Text padding is masked.

$$
\mathrm{Attn}_j=\mathrm{softmax}\left(
\frac{Q_j^v[K_{2j}^{L};K_j^v]^\top}{\sqrt{64}}+M
\right)[V_{2j}^{L};V_j^v].
$$

The Predictor receives both views, with a learned wrist embedding, and proprioceptive history. It computes $H$ once per decision. Map $h$ covers frames $t+2h-1,t+2h$ and reads commands $1$ through $2h$ for $h=1,\ldots,4$. The prefix constraint holds within a single forecast. The action expert can exchange information across the whole chunk.

$$
X_\tau=(1-\tau)\epsilon+\tau A^*,\qquad \epsilon\sim\mathcal N(0,I).
$$

$$
Z_{\tau,h}=W_{\rm out}\mathrm{LN}\left(
H_h+\tau\,\mathrm{MHA}(\mathrm{LN}(H_h),E_{1:2h},E_{1:2h})
\right).
$$

$E$ embeds the current noisy actions, their positions and flow time. At $\tau=0$ the forecast is independent of the sampled noise. The expert still receives $X_0$ directly. At intermediate times the multiplier attenuates both action signal and noise. Its effect on success remains unmeasured.

The first cross-attention reads the map corresponding to each action pair. The second reads all 400 forecast tokens. Both blocks share learned visual K/V projections. No direct text or observed video path bypasses the forecast. At each Euler step we recompute $Z_\tau$ and predict $v_\theta(X_\tau,\tau,Z_\tau,S)$.

## Joint objective

Frozen V-JEPA encodes each pair of future external frames independently, producing targets $Y$. The target pass uses no text or LoRA. The reference budget samples a continuous uniform flow time for each training window. Both modules see identical $X_\tau$.

$$
D(Z,Y)=\mathrm{MAE}(Z,Y)+\mathrm{MSE}(\Delta_h Z,\Delta_h Y),\quad
\Delta_h Z=Z_{h+1}-Z_h.
$$

$$
L=\frac{1}{24}\sum_{i=1}^{24}\mathrm{MSE}(v_i,A_i^*-\epsilon_i)
+\frac{\lambda}{26}\sum_{i=1}^{26}D(Z_i,Y_i).
$$

Two extra forecasts at $\tau=1$ use clean demonstration actions for visual supervision only. They never enter the expert. Flow gradients propagate through the forecast into the Predictor and video LoRA. The maps passed to the expert retain all channels.

The primary run starts with $\lambda=1$. After 300 updates, eight additional training batches measure each loss gradient using fixed bias-corrected AdamW second moments. For each of LoRA and Predictor, compute the median ratio of preconditioned flow to visual gradient norms. Freeze their geometric mean as $\lambda$. This is an experimental scaling rule. Validation examples play no role in calibration. [Design decisions and upstream differences](recipes/README.md)

## Data

| Training suite | Episodes | Eligible windows | Maximum commands |
|---|---:|---:|---:|
| Spatial | 432 | 49,514 | 220 |
| Object | 454 | 63,352 | 280 |
| Goal | 428 | 48,614 | 300 |
| Long (LIBERO-10) | 379 | 98,437 | 520 |
| Total | 1,693 | 259,917 | |

Sample uniformly over complete eight-action windows. Each history pads at its own episode boundary. The two cameras have separate video shard boundaries. The [pinned LeRobot export](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179) uses 1 for an open gripper. The simulator uses −1. State and action standardization uses the training frames only.

The Goal wrist stream lost frame 10,053 under the tested AV1 decoder. The loader verifies the exact timestamp gap before inserting an unused slot. Training excludes the four histories containing that slot, including on decoders that can read the original frame.

## Evaluation

Every 10,000 updates we evaluate loss on one fixed window from each of 128 separate LIBERO-90 episodes across 60 tasks. The selection uses the first shard and excludes training prompt matches. The reported loss is **cross-suite**. It averages the five fixed solver times plus the endpoint visual check. At each checkpoint we also run one fresh-reset development rollout per training task on fixed seeds.

| Step | Cross-suite loss ↓ | Flow MSE ↓ | Map MAE ↓ | Motion MSE ↓ | Development success / 40 |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 3.36009 | 0.44746 | 0.20482 | 0.05755 | 1/40 (2.5%) |
| 20,000 | 3.24382 | 0.42955 | 0.19633 | 0.05717 | 4/40 (10%) |
| 30,000 | 3.21430 | 0.43717 | 0.19318 | 0.05698 | 19/40 (47.5%) |
| 40,000 | 3.21522 | 0.45058 | 0.19214 | 0.05690 | 25/40 (62.5%) |
| 50,000 | 3.24124 | 0.48313 | 0.19154 | 0.05690 | 26/40 (65%) |

![Training loss, cross-suite evaluation, development success and learning rate](results/forecast-dual/learning.png)

On the 40 matched development starts, the last 10,000 updates gained five successes and lost four. LIBERO-90 flow MSE reached its minimum at 20,000 updates. These metrics cover different tasks. [Checkpoint data](results/forecast-dual/checkpoints.csv) · [Matched development starts](results/forecast-dual/development.csv)

### Final LIBERO benchmark

The final checkpoint is fixed in advance. The primary protocol uses the [OpenPI episode limits and cadence](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py) and all 50 supplied initial states per task. Ten settling steps precede control. The policy executes five of eight actions per decision. Count success only when the simulator predicate holds. Report all four series and their unweighted mean. These 40 tasks are familiar. This score measures task execution on benchmark initializations.

| Final checkpoint | Spatial / 500 | Object / 500 | Goal / 500 | Long / 500 | Mean |
|---|---:|---:|---:|---:|---:|
| REI-WAM · 50k | 375/500 (75.0%) | 476/500 (95.2%) | 289/500 (57.8%) | 222/500 (44.4%) | **68.1%** |

Goal and Long account for 489 of the 638 failures. The [per-task table](results/forecast-dual/tasks.csv) includes task instructions, training coverage, trial counts and successful episode lengths.

### Additional checks

On 40 other matched starts, the default policy succeeded 25 times. Executing all eight commands succeeded 24 times. Reusing the first forecast within each five-step integration succeeded 28 times. These small paired comparisons are exploratory. [Protocol and results](results/forecast-dual/README.md#paired-inference-checks)

**Language robustness.** Test canonical instructions and [two fixed rewrites](recipes/paraphrases.json) on 160 additional Spatial starts. Pair all three trials by the rendered views, state and noise seed. Report the fraction successful under all three instructions as well as each marginal rate. These trials stay outside the primary score.

| Original | Rewrite 1 | Rewrite 2 | All three | Captioned rollouts |
|---:|---:|---:|---:|---|
| Pending | Pending | Pending | Pending | Pending |

## Run the experiment

Python 3.11 or 3.12, a compatible PyTorch build, curl, FFmpeg and ffprobe with AV1 support are required. Reserve approximately 50 GB for source data and decoded RGB. The lightweight dependency list below is for simulation and training on a single BF16-capable GPU. The local checks used NumPy 1.26.4, robosuite 1.4.1 and MuJoCo 3.3.2.

~~~bash
python -m pip install -r requirements-recipes.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git assets/libero-sim
git -C assets/libero-sim checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git clone https://github.com/facebookresearch/vjepa2.git assets/vjepa2
git -C assets/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
hf download mnmly/vjepa2.1-vit-base-384 model.safetensors \
  --revision ee3ee8b2a67ed07ca2aa0eb1b95593e1bc16613d --local-dir assets/vision
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir assets/qwen

export ROOT="$PWD/data" PREPARED="$PWD/prepared" ASSETS="$PWD/assets" OUT="$PWD/runs/rei"
python -m recipes.prepare --download --root "$ROOT" --out "$PREPARED" --qwen "$ASSETS/qwen"
python -m pytest -q
# For a headless Linux machine with NVIDIA graphics
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m recipes.check --root "$ROOT" --prepared "$PREPARED" --assets "$ASSETS" --sim
bash recipes/run.sh
~~~

The launcher runs a single configuration. It saves optimizer state every 250 steps. Reuse the same output directory to resume that configuration. Use a fresh directory for a different budget. [Other training budgets, evaluation protocols and limitations](recipes/README.md)
