# REI-WAM

A language-conditioned **world–action model** for robot manipulation. Given four RGB frames and an instruction, V-JEPA forecasts four spatial feature maps covering the next eight frames. A flow-matching Action DiT reads the forecast and the instruction to generate eight robot commands.

**LIBERO-Spatial at step 18,489** · Familiar task success rose from 12.5% to **40% (16/40)** on matched starts. Held-out success remained **0/10**.

![Three successful REI-WAM rollouts showing the robot moving a bowl to the plate from an open drawer, the table and a cabinet](docs/rollouts-18489-prompts.gif)

**Successful rollouts · step 18,489**

Each clip shows the LIBERO instruction sent to Qwen at the start of the episode. The policy reuses the same text cache throughout the rollout. All three examples are familiar tasks. The drawer starts open.

<details>
<summary>Read the three prompts as text</summary>

| Clip | Instruction sent to Qwen |
|---|---|
| Left | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| Center | pick up the black bowl between the plate and the ramekin and place it on the plate |
| Right | pick up the black bowl on the wooden cabinet and place it on the plate |

</details>

[Open drawer rollout · 6.7 s (MP4)](docs/drawer-18489-prompt.mp4) · [All 16 successful rollouts · 1 min 33 s (MP4)](docs/successes-18489-prompts.mp4)

[Model code](rei_wam/model.py) · [Results](#first-results) · [Quick start](#quick-start) · [Diagram and equations (PDF)](docs/architecture.pdf) · [Interactive diagram (HTML)](docs/architecture.html)

![REI-WAM architecture with the video path on the left and Qwen KV cache on the right](docs/architecture.png)

The tabs in the image are a preview. After cloning, open [docs/architecture.html](docs/architecture.html) locally to select a video block, action index, attention head or Euler step. The file works offline.

## What the model predicts

For “pick up the black bowl next to the cookie box and place it on the plate”, the policy needs to choose the right bowl, approach it and move it to the plate. The research question is whether a **spatial forecast of the demonstration** can guide those actions. The model predicts what comes next under the demonstrated behavior. It cannot simulate the outcome of an arbitrary candidate action.

| Tensor | Shape per example | Meaning |
|---|---|---|
| Observation | `4 × 160 × 160 × 3` | RGB frames from $t-3$ through $t$ |
| Text prefix | `12 × 2 × 2 × L × 64` | Selected layers, K/V, two KV heads, tokens, channels |
| Observed video | `200 × 768` | Two frame pairs, each on a $10\times10$ grid |
| Forecast $\widehat Z$ | `4 × 100 × 768` | Four ordered maps of future features |
| Action chunk $A$ | `8 × 7` | Translation, rotation and gripper command at each step |

The same two-frame stride connects video and control throughout the model. An action at time $t$ leads to the observation at $t+1$.

| Map | Future frames relative to $t$ | Aligned actions relative to $t$ |
|---|---|---|
| 0 | +1, +2 | 0, 1 |
| 1 | +3, +4 | 2, 3 |
| 2 | +5, +6 | 4, 5 |
| 3 | +7, +8 | 6, 7 |

## 1. Language-conditioned video forecast

[Video block implementation](rei_wam/video.py) · [Forecast and targets](rei_wam/model.py)

Frozen **Qwen2.5-0.5B-Instruct** processes the instruction once, with a trailing newline. Video block $j$ reads the cached keys and values of Qwen layer $2j$, counting from one. Text states stay fixed throughout the video pass.

The **V-JEPA 2.1 ViT-B/16** patch embedding converts four RGB frames to 200 tokens. We append 400 copies of a single learned query $q_f$. The resulting 600 tokens occupy a $6\times10\times10$ grid. The last four temporal positions represent the future. Their inputs contain no future pixels.

$$
X_0 = [E_{\mathrm{patch}}(I_{t-3:t}) \,;\, \mathbf{1}_{400} q_f^\top]
$$

![The twelfth video block reads the twenty-fourth Qwen layer. The bottom matrix shows the video mask.](docs/video-block.png)

**Joined Attention.** Every video block has one rank-8 LoRA update on its fused QKV projection. For row-vector inputs, $A_j$ maps 768 channels to 8 and $B_j$ maps 8 to 2,304. The frozen projection retains its bias.

$$
[Q_v,K_v,V_v] = \mathrm{QKV}_{0,j}(U) + \frac{16}{8} U A_j B_j,
\qquad U = \mathrm{LN}(X_{j-1})
$$

For each of the 12 heads, the keys and values are concatenated along the token axis. A single softmax covers all visible text and video tokens.

$$
K_j=[K^{\mathrm{text}}_{2j};R_v K_v],\qquad
V_j=[V^{\mathrm{text}}_{2j};V_v]
$$

$$
O_j=\mathrm{softmax}\left(\frac{(R_v Q_v)K_j^\top}{\sqrt{64}}+M_v\right)V_j
$$

- **Video positions.** $R_v$ applies V-JEPA's rotary encoding to the time, row and column coordinates of video queries and keys. This includes all 400 future queries.
- **Text positions.** Qwen has already rotated its keys. We interleave the two halves of each key to put rotary pairs next to each other. Values keep their channel order. We repeat each of the two KV heads six times. This matches the tensor layout without assuming that both models learned the same feature space.
- **Mask.** Observed tokens read valid text and observed video. Future queries also read one another in both directions. Mask entries are zero for visible keys and $-\infty$ otherwise.

Each block retains the V-JEPA output projection, residual connections, normalization and MLP. After the final LayerNorm, the last 400 outputs form $\widehat Z$. There is no separate prediction Transformer.

## 2. From predicted maps to actions

[Action DiT implementation](rei_wam/action.py)

The expert projects eight noisy 7D commands to width 160 and adds learned action positions. Both blocks use bidirectional self-attention over the eight actions (five heads), cross-attention (12 heads), and a GELU MLP of width 480. Each sublayer has a residual connection and a time-conditioned pre-norm.

![Action six in the first DiT block reads text and the last predicted map](docs/action-block.png)

**Direct visual keys and values.** Flatten the four maps to 400 patches and split the 768 channels into 12 contiguous slices. Head $h$ uses the same slice $Z_h$ for its visual keys and values. There are no learned visual $W_K$ or $W_V$ matrices, no pooling and no second rotation of the forecast.

$$
Z_h=\mathrm{reshape}(\widehat Z,400,768)_{:,64h:64(h+1)},\qquad h=0,\ldots,11
$$

For block $b\in\{1,2\}$, let $U$ be the action states after the self-attention residual. The continuous flow time $\tau$ controls the normalization through a sinusoidal time embedding and an MLP.

$$
\mathrm{AdaLN}(U,\tau)=(1+\gamma(\tau))\odot\mathrm{LN}(U)+\beta(\tau)
$$

$$
Q_h=\mathrm{AdaLN}(U,\tau)W_{Q,h},\quad
K_h=[K^{\mathrm{text}}_{12b,h};Z_h],\quad
V_h=[V^{\mathrm{text}}_{12b,h};Z_h]
$$

$$
H_h=\mathrm{softmax}\left(\frac{Q_hK_h^\top}{8}+M_b\right)V_h,\qquad
U'=U+\mathrm{Concat}(H_0,\ldots,H_{11})W_O
$$

$W_O$ maps 768 channels back to 160. The mask controls **direct visual access** in each cross-attention layer. Action self-attention can still share information across the chunk.

| Block | Text source | Visible visual keys for action $i$ |
|---|---|---|
| 1 · local | Qwen layer 12 | 100 patches in map $\lfloor i/2\rfloor$ |
| 2 · global | Qwen layer 24 | All 400 patches |

## 3. Joint training and sampling

For supervision, the original frozen V-JEPA encodes each future frame pair independently. Layer normalization acts on each patch's 768 channels. The four targets can be cached before training. Inference uses only the adapted video path.

$$
Z^*_i=\mathrm{LN}\left(E_{\mathrm{frozen}}(I_{t+2i+1},I_{t+2i+2})\right),\quad i=0,1,2,3
$$

Let $A$ denote the standardized demonstration actions. Sample Gaussian noise $\epsilon$ and a uniform flow time $\tau$ per example.

$$
A_\tau=(1-\tau)\epsilon+\tau A,\qquad \epsilon\sim\mathcal N(0,I),\quad \tau\sim\mathcal U(0,1)
$$

$$
\mathcal L_{\mathrm{video}}=\mathrm{mean}\left|\widehat Z-Z^*\right|
$$

$$
\mathcal L_{\mathrm{flow}}=\mathrm{mean}\left[\left(v_\phi(A_\tau,\tau,\widehat Z,\mathrm{KV}_{\mathrm{text}})-(A-\epsilon)\right)^2\right]
$$

$$
\mathcal L=\mathcal L_{\mathrm{flow}}+\mathcal L_{\mathrm{video}}
$$

Both losses have unit weight. The action expert always receives the **predicted** maps. The flow gradient passes through $\widehat Z$ to the video adapters and shared query. Real future frames enter only through the video target.

**Sampling.** Compute the forecast once. Starting from $\epsilon$, integrate the velocity field with five explicit Euler steps.

$$
A^{(0)}=\epsilon,\qquad
A^{(s+1)}=A^{(s)}+\frac{1}{5}v_\phi(A^{(s)},s/5,\widehat Z,\mathrm{KV}_{\mathrm{text}}),\qquad s=0,\ldots,4
$$

Undo action standardization, execute the first four commands, refresh the four-frame history and replan. The instruction cache can be reused until the instruction changes.

[Full equation sheet](docs/rei-wam-formulas.png)

### Training recipe

| Trainable component | Parameters |
|---|---:|
| Fused QKV LoRA in 12 video blocks | 294,912 |
| Shared future query | 768 |
| Action DiT | 1,404,007 |
| **Total trainable** | **1,699,687** |

This count excludes the frozen weights of Qwen and V-JEPA.

- **Data.** [LIBERO in LeRobot format](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179). Training used 351 Spatial episodes (40,072 windows) and 347 Goal episodes (40,900 windows). Spatial tasks 3 and 8 were held out. Goal task 0 was excluded. Another 32 Goal episodes were reserved for diagnostics and model selection.
- **Batch.** 12 Spatial windows, 6 Goal windows and 3 matched pairs of Goal windows. Each pair shares its noise and flow time. The pairs contrast object choice at the start or destination choice while carrying. Within each task pair, the sampler finds three nearby images by mean absolute RGB distance at $20\times20$ and chooses the one with the largest difference in mean XYZ command over the next four actions.
- **Optimization.** AdamW, weight decay 0.01, gradient norm limit 1, batch 24 in six microbatches. Peak learning rates are $10^{-4}$ for LoRA and $2.2\times10^{-4}$ for the query and expert. Linear warmup lasts 300 steps, then cosine decay to 10% of peak. The planned budget is 50,000 updates with validation every 10,000. We also evaluated the saved checkpoint at step 18,489 on macOS.

## First results

### Closed-loop evaluation

At step 18,489 the policy completed **16 of 40 familiar trials (40%)**, up from 5 of 40 (12.5%). It succeeded at least once on each of the eight familiar tasks. **Both checkpoints scored 0/10 on held-out tasks.**

| LIBERO-Spatial | Step 9,833 | Step 18,489 |
|---|---:|---:|
| Familiar · task completed | 5/40 (12.5%) | **16/40 (40%)** |
| Familiar · bowl lifted ≥ 5 cm | 14/40 (35%) | 28/40 (70%) |
| Held out · task completed | 0/10 | 0/10 |
| Held out · bowl lifted ≥ 5 cm | 0/10 | 0/10 |

We evaluated both checkpoints on macOS with PyTorch MPS. Each task used five simulator starts (S0–S4). We verified identical initial RGB checksums and random seeds across all 50 pairs. LIBERO checks whether the target bowl reaches the plate within 220 commands. The lift count includes successful trials. These results cover a small set of starts in one suite.

![Target bowl lift and task success for all 50 matched starts at steps 9,833 and 18,489](docs/rollouts.png)

Green marks task completion. Orange marks a lift of at least 5 cm without completion. Gray marks the remaining trials. Each cell gives the maximum lift in centimeters. The last two rows are held-out tasks. [All 100 trial records (CSV)](docs/rollouts.csv)

- **Familiar tasks.** The later checkpoint gained 14 successes and lost 3. Both checkpoints succeeded on 2 of the same starts. The biggest gain came from the bowl between the plate and the ramekin (0/5 to 4/5). The open top drawer improved from 0/5 to 2/5.
- **Held-out tasks.** The median distance from the gripper center to the target bowl center at first closure fell from 27.0 cm to 20.9 cm. The corresponding distance on familiar tasks was 7.6 cm at step 18,489. The policy still closed far from the target on both held-out tasks.
- **Scheduled check.** The earlier [step 10,000 evaluation](docs/validation.json) used only states 0 and 1 on each held-out task and scored 0/4. We report it separately from the five-start comparison.

<details>
<summary>Earlier rollout videos · step 9,833</summary>

![Step 9,833 on task 2, initial state 0](docs/rollout-9833-prompt.gif)

Task 2, initial state 0. The policy moves the bowl from the ramekin to the plate. [Watch the five successes at step 9,833 (MP4)](docs/successes-9833-prompts.mp4)

</details>

### Optimization and validation

![Total training loss, flow MSE and forecast MAE through step 18,475](docs/training.png)

Thin lines show 742 training measurements through step 18,475, the last logged update before the checkpoint. Dark lines show a trailing mean of ten records. [Training CSV](docs/training.csv)

We evaluated steps 10,000 and 18,489 locally on the same recorded windows with fixed noise and flow times. Step 18,489 was an extra evaluation between scheduled checks. The rollout baseline above is step 9,833. [Local validation and instruction probes (JSON)](docs/validation-macos.json)

| Split | Step | Windows | Total loss | Flow MSE | Video MAE | Copy MAE | XYZ action MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spatial · held-out tasks | 10,000 | 162 | 0.71498 | 0.53162 | 0.18336 | 0.15600 | 0.22647 |
| Spatial · held-out tasks | 18,489 | 162 | 0.71088 | 0.53340 | 0.17748 | 0.15600 | 0.22781 |
| Goal · reserved episodes | 10,000 | 64 | 0.69304 | 0.52281 | 0.17023 | 0.14811 | 0.12585 |
| Goal · reserved episodes | 18,489 | 64 | 0.66290 | 0.49943 | 0.16347 | 0.14811 | 0.11289 |

On held-out Spatial tasks, the lower total loss came from improved video MAE. Flow MSE and XYZ action MAE rose slightly. Both errors fell on the reserved Goal episodes.

**The forecast still underestimates motion.** Repeating the frozen embedding of the last observed pair across all four future positions gives lower MAE. On held-out Spatial, the forecast's excess error over this copy baseline narrowed from 17.5% to 13.8%. The RMS magnitude of changes between predicted maps fell from 15.9% to 15.1% of the target changes. The copy baseline is used only for evaluation.

### Does the policy use language?

We swapped instructions while holding observation and sampling noise fixed. A win means the correct instruction produced lower mean absolute XYZ action error against the demonstration over eight actions.

![Instruction-swap comparisons at both Spatial checkpoints and the original Goal check](docs/instructions.png)

On held-out Spatial, the correct instruction won in **59/162 windows (36.4%)** at step 18,489, down from 76/162 (46.9%) at step 10,000. The Goal probes shown here come from the [scheduled step 10,000 check](docs/validation.json) only. Some probes reuse the same windows.

At step 18,489, changing only the video encoder's instruction shifted the first four XYZ commands by 0.0069 on average. Changing only the expert's instruction shifted them by 0.0715 in dataset action units. The expert responds to language, but the correct instruction did not reliably improve held-out actions.

![Attention mass on the text and each predicted frame pair for eight action indices](docs/attention.png)

Each row sums attention over text tokens or a map's 100 patches, averaged over 12 heads and five Euler steps. Dashes mark masked entries. This is **one** Spatial task 0 window at step 9,833, observation index 19, noise seed 4371. Attention mass describes where the policy reads. The instruction swaps above measure the effect on actions. [Attention data](docs/attention.json)

## Quick start

This repository contains the REI-WAM model, a training update for prepared batches, sampling code, tests and evaluation artifacts. The trained policy checkpoint, dataset conversion pipeline and simulator runner are outside this release. The pretrained backbones alone do not reproduce the reported behavior.

### Run the tests

From the repository root with Python 3.11 and PyTorch installed, run the CPU checks without downloading any weights.

```bash
python -m unittest discover -s tests -v
```

### Load the backbones

Use a compatible PyTorch and torchvision build for your device. The video loader imports the [upstream V-JEPA implementation](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812) and loads the [ViT-B safetensors conversion](https://huggingface.co/mnmly/vjepa2.1-vit-base-384). The text loader uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Their respective terms apply.

```bash
python -m pip install -r requirements.txt
mkdir -p assets
git clone https://github.com/facebookresearch/vjepa2.git assets/vjepa2
git -C assets/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
export PYTHONPATH="$PWD/assets/vjepa2:$PYTHONPATH"
hf download mnmly/vjepa2.1-vit-base-384 model.safetensors \
  --revision ee3ee8b2a67ed07ca2aa0eb1b95593e1bc16613d --local-dir assets/vision
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir assets/qwen
```

### Trace one forward pass

This example uses synthetic inputs to check the interface. Replace them with a real demonstration window for training.

```python
import torch
from rei_wam import ReiWAM, future_targets
from rei_wam.backbones import load_text, load_video

encoder = load_video("assets/vision/model.safetensors")
model = ReiWAM(encoder)
qwen, tokenizer = load_text("assets/qwen")
prefix = model.prefix(qwen, tokenizer, ["put the bowl on the plate"])
del qwen

rgb = torch.zeros(1, 4, 160, 160, 3, dtype=torch.uint8)
future_rgb = torch.zeros(1, 8, 160, 160, 3, dtype=torch.uint8)
actions = torch.zeros(1, 8, 7)  # standardized demonstration commands

observed = model.observe(rgb)
targets = future_targets(encoder, future_rgb)
losses = model(observed, prefix, targets, actions)
losses["loss"].backward()

model.eval()
chunk = model.sample(observed, prefix)
print(chunk.shape)  # torch.Size([1, 8, 7])
```

For the full update, use [`optimizer_for` and `train_step`](rei_wam/training.py) with the batch order above. Cache observation tokens, text KV and target maps in float16. Restore the observations and targets to float32 before a training step. Standardize each action dimension with the Spatial training statistics for both suites and a minimum standard deviation of $10^{-4}$.

Save `model.learned_state()` and restore it with `model.restore(weights)`. A training snapshot stores these weights under `snapshot["model"]`. Keep the action statistics alongside the checkpoint. To reproduce the simulator convention, undo standardization, threshold the last coordinate at 0.5, map the resulting bit $g$ to $1-2g$ and clip commands to $[-1,1]$.

### Implementation check

On one real Spatial window at checkpoint 9,833, the compact implementation loaded all 68 learned tensors. With identical cached inputs and noise, the forecast, velocity and sampled chunk matched the original implementation exactly on CPU. Recomputing Qwen's prefix gave a maximum absolute difference of $2.51\times10^{-6}$ or less in standardized actions. This checks one example, not numerical equivalence across all devices.

Regenerate the plots from the included measurements with `python -m pip install matplotlib numpy` followed by `python docs/plots.py`.
