# REI-WAM

**With a separate Predictor** · 9,028,999 trainable parameters · [Training results](#training-results) · [Rollout videos](#rollout-videos) · [Run the model](#run-the-model)

REI-WAM predicts how a scene will change over eight frames, then generates eight robot commands. The policy sees four RGB frames, four robot states and a language instruction. It executes the first four commands before observing the scene again.

The `with-predictor` branch runs V-JEPA on 200 observed tokens. A separate two-block decoder predicts 400 future features from the scene and robot state history.

![REI-WAM architecture showing the visual trajectory, text memory and state inputs to both action blocks](docs/architecture.svg)

## Training results

**LIBERO-Spatial development rollouts · 40,000 updates.** REI-WAM completed **32 of 40** trials on familiar tasks and **0 of 10** on held-out tasks. At 50,000 updates both totals stayed the same, with four familiar trials changing outcome. We selected 40,000 for the language probe because it had the lower validation loss at the tied success rate.

| Updates | Validation loss ↓ | Flow MSE ↓ | Video MAE ↓ | Familiar ↑ | Held out ↑ |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.5749 | 0.4264 | 0.1485 | 18/40 (45%) | 0/10 |
| 20,000 | 0.5331 | 0.3903 | 0.1428 | 22/40 (55%) | 0/10 |
| 30,000 | 0.5405 | 0.3987 | 0.1418 | 25/40 (62.5%) | 0/10 |
| 40,000 | 0.5649 | 0.4234 | 0.1415 | **32/40 (80%)** | 0/10 |
| 50,000 | 0.6091 | 0.4678 | 0.1413 | **32/40 (80%)** | 0/10 |

- Training used 319 Spatial and 343 Goal episodes from [LIBERO LeRobot v3](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179). The loss covers 272 fixed windows from 68 separate episodes across both suites. Noise and flow times are fixed.
- Rollouts used five fresh simulator resets per Spatial task, 10 settling steps and up to 220 policy steps. We matched all initial image hashes across checkpoints. The two withheld tasks involve the bowl on the stove and the bowl at the center of the table. These are repeated development checks on the same starts.
- The [historical run](docs/archive/NOTICE.md) used a different policy and evaluation design. Its score cannot isolate the effect of the Predictor. The [full Spatial protocol](benchmark/README.md) is a separate experiment.

[Configuration](results/predictor/config.json) · [Data split](results/predictor/split.json) · [Metrics](results/predictor/metrics.json) · [250 trial records](results/predictor/rollouts.csv) · [Checkpoint hashes](results/predictor/SHA256SUMS)

### Prompt robustness on new starts

The 40,000-step checkpoint completed **30/40** familiar trials with the original wording. On the exact same starts it completed **8/40** with shorter instructions and **9/40** with the destination first. These are 50 new starts with three paired attempts each. The model ran locally on MPS with the same noise seed and initial RGB hash within every triple.

| Prompt | Familiar | Held out | All starts |
|---|---:|---:|---:|
| Original | 30/40 (75%) | 0/10 | 30/50 (60%) |
| Short paraphrase | 8/40 (20%) | 0/10 | 8/50 (16%) |
| Destination first | 9/40 (22.5%) | 0/10 | 9/50 (18%) |

Only **4/40** familiar starts succeeded under all three prompts. On **19/40**, only the original succeeded. For example, the bowl beside the cookie box went from 4/5 to 0/5 with either rewrite, while the bowl on top of that box scored 4/5, 5/5 and 3/5. The policy is sensitive to wording. This test cannot identify which module causes the sensitivity.

[Prompt texts](benchmark/prompts.json) · [150 paired attempts](results/predictor/prompts.jsonl) · [Per-task results and protocol](benchmark/README.md#prompt-robustness)

### Final evaluation

The separate [full Spatial run](benchmark/README.md#full-spatial-training-and-evaluation) trains on all 432 demonstrations. Its evaluation uses 10 tasks × 50 official starts × 3 evaluation seeds. Dashes indicate pending or unmeasured results. The development and prompt tests above use different cohorts.

| LIBERO suite | Tasks | Seed(s) | Successes / trials | Success rate |
|---|---:|---|---:|---:|
| Spatial | — | — | — | — |
| Object | — | — | — | — |
| Goal | — | — | — | — |
| Long | — | — | — | — |
| **Mean** | — | — | — | — |

| Device | Precision | Peak VRAM | Updates/s | Training hours | Decision latency p50 / p95 |
|---|---|---:|---:|---:|---:|
| — | — | — | — | — | — |

Measure latency at batch size one over one full decision with a cached instruction, including the visual forecast and all five Euler evaluations.

## Rollout videos

Reserve one clip per row. Show the exact instruction in the video. [Clip filenames and caption format](docs/videos/README.md).

| Example | Instruction sent to Qwen | Step / start | Video |
|---|---|---|---|
| Familiar task | — | — | Pending |
| Held-out task | — | — | Pending |
| Failure case | — | — | Pending |

## Architecture

### 1. Observe the scene

One frozen Qwen2.5-0.5B-Instruct prefill supplies the even-numbered layers 2 through 24. The 12 V-JEPA 2.1 ViT-B/16 blocks each read their corresponding text K/V pair. Four 160 × 160 images form two temporal pairs of 100 patches each.

$$
[Q_j,K_j,V_j] = \mathrm{QKV}_{0,j}(U_j) + \frac{32}{16}U_j A_j B_j,\qquad U_j=\mathrm{LN}(X_{j-1})
$$

$$
O_j = \mathrm{softmax}\left(\frac{(R Q_j)[K_L^{2j}; R K_j]^\top}{\sqrt{64}}+M_j\right)[V_L^{2j};V_j]
$$

Semicolons inside brackets denote token concatenation. Qwen keys already carry text RoPE. The video stream applies its native rotary embedding to queries and keys using time, row and column. The mask hides padding. Each of the two text KV heads serves six video heads. [Video blocks](rei_wam/video.py)

### 2. Forecast four maps

The [Predictor](rei_wam/predictor.py) projects the observed features to 384 channels and appends four projected robot states. Each of its two pre-norm decoder blocks uses eight heads, bidirectional self-attention over 400 queries, cross-attention to 204 memory tokens and an MLP of width 1,536. One learned query vector is shared across all future positions. Fixed sinusoidal codes identify the time, row and column of each patch.

$$
Z_{\mathrm{obs}}=E_\theta(I,KV_L),\qquad
\widehat Z_{\mathrm{future}}=P_\phi(Z_{\mathrm{obs}},S)
$$

The decoder projects each output to 768 channels. Language enters through the observed features. State history conditions both the forecast and the action blocks.

The observed features are the 200 normalized outputs of the last video block. Each of the four future maps covers two frames and retains the 10 × 10 spatial grid. The batch axis is omitted below.

$$
Z=[Z_{\mathrm{obs}};\operatorname{flatten}_{h,p}(\widehat Z_{\mathrm{future}})]\in\mathbb R^{600\times768}
$$

### 3. Generate the action chunk

Both [Action DiT](rei_wam/action.py) blocks use width 256, AdaLN conditioned on flow time, eight self-attention heads and twelve visual cross-attention heads. In self-attention, eight action queries read four state tokens and all eight actions. The four state tokens are read-only.

In cross-attention, each head reads a 64-channel slice of the trajectory directly as both visual keys and values. The observed and predicted tokens share **one softmax** with the valid text tokens.

$$
Q_b=\mathrm{AdaLN}(H_b,\tau)W_{Q,b},\qquad
Y_b=\mathrm{softmax}\left(\frac{Q_b[K_L^{12b};Z]^\top}{8}+M_b\right)[V_L^{12b};Z]
$$

The heads are concatenated before the output projection. Each cross-attention block adds its result to the action stream.

| Action pair | Block 1 · Qwen 12 + all observations + paired future | Block 2 · Qwen 24 + all observations + all futures |
|---|---|---|
| 0, 1 | Frames +1, +2 | Frames +1 through +8 |
| 2, 3 | Frames +3, +4 | Frames +1 through +8 |
| 4, 5 | Frames +5, +6 | Frames +1 through +8 |
| 6, 7 | Frames +7, +8 | Frames +1 through +8 |

### 4. Train jointly from pretrained backbones

Initialize fresh LoRA adapters, the separate Predictor and the Action DiT. Start a new optimizer. The frozen V-JEPA backbone encodes the four real future frame pairs independently for supervision. The policy receives only the predicted future. Both losses backpropagate through the forecast.

$$
A_\tau=(1-\tau)\epsilon+\tau A,\qquad \epsilon\sim\mathcal N(0,I),\quad \tau\sim\mathcal U(0,1)
$$

$$
\mathcal L=\operatorname{MSE}(v_\theta(A_\tau,\tau,Z,S,KV_L),A-\epsilon)+
\operatorname{MAE}(\widehat Z_{\mathrm{future}},\operatorname{stopgrad}(Z_{\mathrm{target}}))
$$

| Component | Trainable parameters |
|---|---:|
| Frozen Qwen and V-JEPA base weights | 0 |
| QKV LoRA in 12 video blocks, rank 16 and alpha 32 | 589,824 |
| Two-block Predictor including the state projection | 5,328,768 |
| Action DiT including state history | 3,110,407 |
| **Total** | **9,028,999** |

## Run the model

The model package contains the policy, a training update and the sampler. See the [benchmark guide](benchmark/README.md) for the Spatial evaluation protocol.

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

### Check the interface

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
states = torch.zeros(1, 4, 8)   # chronological, standardized
actions = torch.zeros(1, 8, 7)  # standardized demonstration commands

observed = model.observe(rgb)
targets = future_targets(encoder, future_rgb)
losses = model(observed, prefix, states, targets, actions)
losses["loss"].backward()

model.eval()
chunk = model.sample(observed, prefix, states)
print(chunk.shape)  # torch.Size([1, 8, 7])
```

The example uses synthetic tensors. For training, align observations and states at steps $t-3$ through $t$, commands at $t$ through $t+7$, and future images at $t+1$ through $t+8$. Keep windows inside episode boundaries. Fit normalization on training episodes only and save it alongside `model.learned_state()`. Restore weights only from this branch with `model.restore(weights)`.

### Training schedule

[Training code](rei_wam/training.py) expects 24 windows per update, split into six microbatches. The Spatial + Goal recipe uses 12 Spatial windows, six Goal windows and three adjacent pairs of Goal windows with different instructions. Each pair shares its flow time and noise. The recipe covers two suites. The four-suite table above is reserved for a separate full benchmark evaluation.

```python
from rei_wam.training import optimizer_for, train_step

optimizer = optimizer_for(model)
# Call once per prepared batch with a one-based step index.
loss = train_step(model, optimizer, step, observed, prefix, states, targets, actions)
```

AdamW uses peak learning rates of 0.0001 for LoRA and 0.00022 for the other trainable weights. Warm up for 300 steps, then apply cosine decay to 10% of peak by step 50,000. Clip the gradient norm to 1. Validation is scheduled externally every 10,000 updates.

At inference, cache the instruction until it changes. Compute one visual trajectory per observation and reuse it for five Euler steps from Gaussian noise. Undo action normalization before applying the simulator's gripper convention. Execute the first four commands and refresh the observation history.
