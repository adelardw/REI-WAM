# REI-WAM

**Without a separate Predictor** · 3,700,999 trainable parameters in this run · [Training results](#training-results) · [Architecture](#architecture) · [Rollout videos](#rollout-videos) · [Run the model](#run-the-model)

REI-WAM predicts how a scene will change over eight frames, then generates eight robot commands. The policy sees four RGB frames, four robot states and a language instruction. It executes the first four commands before observing the scene again.

The `without-predictor` branch predicts the future inside V-JEPA. Its 12 video blocks process 200 observed tokens and 400 future queries together.

To restore the measured checkpoints, use the [run configuration](#load-the-measured-configuration). The source defaults use a lower LoRA rank and a narrower Action DiT.

## Training results

**LIBERO-Spatial · 50,000 updates per model.** Both models completed **32/40 familiar trials (80%)** at the final checkpoint. The highest observed score was **35/40 (87.5%)** without a separate Predictor at 40,000 updates. Neither model completed a held-out task at any checkpoint.

| Updates | With Predictor · familiar | Without Predictor · familiar | With · held out | Without · held out |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 18/40 (45%) | 14/40 (35%) | 0/10 (0%) | 0/10 (0%) |
| 20,000 | 22/40 (55%) | 22/40 (55%) | 0/10 (0%) | 0/10 (0%) |
| 30,000 | 25/40 (62.5%) | 27/40 (67.5%) | 0/10 (0%) | 0/10 (0%) |
| 40,000 | **32/40 (80%)** | **35/40 (87.5%)** | 0/10 (0%) | 0/10 (0%) |
| 50,000 | **32/40 (80%)** | 32/40 (80%) | 0/10 (0%) | 0/10 (0%) |

Each checkpoint used the same 50 simulator starts. Five starts per task cover eight familiar tasks and two held-out tasks. We matched seeds and initial RGB hashes across all 500 rollouts. Each reset includes 10 settling steps, followed by up to 220 policy steps. Bold marks each model’s best familiar score.

At 40,000 updates, four starts succeeded only without the Predictor and one only with it. At 50,000, each model solved five starts that the other missed. A single training seed and repeated development starts limit what we can conclude about the architectures. A full LIBERO benchmark uses a separate evaluation.

### Validation loss

Validation loss is the sum of action flow MSE and future feature MAE. Both models saw the same 272 fixed validation windows from 68 reserved episodes, with 128 windows from Spatial and 144 from Goal. Noise and flow times were fixed. These losses cover both suites. The rollout scores above cover Spatial only.

| Updates | With · loss | Flow MSE | Video MAE | Without · loss | Flow MSE | Video MAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.57493 | 0.42639 | 0.14855 | 0.58184 | 0.42607 | 0.15577 |
| 20,000 | 0.53313 | 0.39031 | 0.14282 | 0.53646 | 0.38475 | 0.15171 |
| 30,000 | 0.54048 | 0.39867 | 0.14182 | 0.53224 | 0.38218 | 0.15007 |
| 40,000 | 0.56489 | 0.42341 | 0.14148 | 0.53435 | 0.38491 | 0.14944 |
| 50,000 | 0.60908 | 0.46779 | 0.14130 | 0.55408 | 0.40495 | 0.14913 |

The lowest validation loss came at 20,000 updates with the Predictor and 30,000 without it. At 40,000 updates the separate Predictor had lower video error, while the integrated model had lower flow error and completed three more familiar trials.

<details>
<summary>Successes by task at every checkpoint</summary>

Each cell shows **with Predictor · without Predictor**, in successes out of five starts for each model. The instruction asks the robot to move the black bowl from the listed location onto the plate.

| ID | Bowl location | Split | 10k | 20k | 30k | 40k | 50k |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Beside the cookie box | Familiar | 1 · 4 | 3 · 4 | 3 · 4 | 5 · 5 | 4 · 4 |
| 1 | In the top drawer | Familiar | 0 · 0 | 1 · 1 | 3 · 3 | 3 · 4 | 4 · 4 |
| 2 | On the ramekin | Familiar | 3 · 2 | 5 · 4 | 3 · 4 | 3 · 5 | 2 · 4 |
| 3 | On the stove | Held out | 0 · 0 | 0 · 0 | 0 · 0 | 0 · 0 | 0 · 0 |
| 4 | Between the plate and ramekin | Familiar | 3 · 1 | 2 · 3 | 4 · 3 | 5 · 5 | 5 · 5 |
| 5 | On the cookie box | Familiar | 3 · 3 | 2 · 3 | 4 · 3 | 5 · 4 | 5 · 4 |
| 6 | Beside the plate | Familiar | 2 · 1 | 3 · 2 | 2 · 3 | 2 · 3 | 3 · 3 |
| 7 | Beside the ramekin | Familiar | 5 · 2 | 4 · 2 | 2 · 4 | 5 · 5 | 5 · 4 |
| 8 | At the center of the table | Held out | 0 · 0 | 0 · 0 | 0 · 0 | 0 · 0 | 0 · 0 |
| 9 | On the wooden cabinet | Familiar | 1 · 1 | 2 · 3 | 4 · 3 | 4 · 4 | 4 · 4 |

</details>

<details>
<summary>Paired outcomes on the 40 familiar starts</summary>

| Updates | Both succeeded | Only with | Only without | Both failed |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 7 | 11 | 7 | 15 |
| 20,000 | 15 | 7 | 7 | 11 |
| 30,000 | 17 | 8 | 10 | 5 |
| 40,000 | 31 | 1 | 4 | 4 |
| 50,000 | 27 | 5 | 5 | 3 |

On each of the 10 held-out starts, both models failed at every checkpoint. The [paired counts](results/matched-starts.csv) also include the two-sided exact McNemar test, computed from discordant pairs at each checkpoint. The tests are exploratory.

</details>

<details>
<summary>Training losses, model size and runtime</summary>

Training used 319 Spatial episodes and 343 Goal episodes from [LIBERO LeRobot v3](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179). Both runs started from the same pretrained backbones, with matching initial weights for the shared trainable layers. They used seed 1912, batch size 24, microbatches of four, LoRA rank 16 with alpha 32, and a two-block Action DiT of width 256 with eight self-attention heads.

These are individual training batches logged at each checkpoint. The validation table averages all 272 reserved windows.

| Updates | With · loss | Flow MSE | Video MAE | Without · loss | Flow MSE | Video MAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.45703 | 0.31303 | 0.14400 | 0.47984 | 0.32601 | 0.15383 |
| 20,000 | 0.41639 | 0.27565 | 0.14073 | 0.48152 | 0.32710 | 0.15442 |
| 30,000 | 0.36005 | 0.22192 | 0.13813 | 0.38797 | 0.23879 | 0.14918 |
| 40,000 | 0.32815 | 0.19265 | 0.13550 | 0.34578 | 0.19842 | 0.14736 |
| 50,000 | 0.24955 | 0.11425 | 0.13531 | 0.32091 | 0.17444 | 0.14647 |

| Model | Trainable parameters | Time to step 50,000 | Updates/s | Peak tensor allocation |
| --- | ---: | ---: | ---: | ---: |
| With Predictor | 9,028,999 | 7.82 h | 1.78 | 692 MiB |
| Without Predictor | 3,700,999 | 8.23 h | 1.69 | 622 MiB |

Both runs used one RTX 4090 with FP16 mixed precision. Elapsed time includes the first four validations and ends immediately before the fifth. PyTorch records the peak memory allocated to tensors. Total device memory use can be higher.

</details>

### Run records

| Model | Run settings | Training | Validation | Spatial trials | Weights |
| --- | --- | --- | --- | --- | --- |
| With Predictor | [Config](results/predictor/config.json) | [1,003 samples](results/predictor/training.csv) | [5 checkpoints](results/predictor/metrics.json) | [250 rollouts](results/predictor/rollouts.csv) | [SHA-256](results/predictor/SHA256SUMS) |
| Without Predictor | [Config](results/without-predictor/config.json) | [1,003 samples](results/without-predictor/training.csv) | [5 checkpoints](results/without-predictor/metrics.json) | [250 rollouts](results/without-predictor/rollouts.csv) | [SHA-256](results/without-predictor/SHA256SUMS) |

[Shared episode split](results/predictor/split.json) · [Paired outcomes](results/matched-starts.csv) · [Earlier policy and evaluation](docs/archive/NOTICE.md)

The weight manifests identify the five model checkpoints and the optimizer resume file for each run. The repository contains the measurements and checksums. Model binaries are stored separately.

### Prompt robustness on new starts

We tested reworded instructions only on the **model with a separate Predictor at 40,000 updates**. It matched the 50,000-step familiar score with lower validation loss. The probe used 50 new starts on MPS with the same initial RGB hash and noise seed for each set of three prompts.

| Prompt | Familiar | Held out | All starts |
|---|---:|---:|---:|
| Original | 30/40 (75%) | 0/10 | 30/50 (60%) |
| Short paraphrase | 8/40 (20%) | 0/10 | 8/50 (16%) |
| Destination first | 9/40 (22.5%) | 0/10 | 9/50 (18%) |

Only **4/40** familiar starts succeeded under all three prompts. On **19/40**, only the original succeeded. For example, the bowl beside the cookie box went from 4/5 to 0/5 with either rewrite, while the bowl on top of that box scored 4/5, 5/5 and 3/5. This test measures sensitivity to wording. It cannot identify which module causes that sensitivity.

[Exact prompts and all 150 attempts](results/predictor/prompts.jsonl)

### Final evaluation

The table below is reserved for full-suite evaluations with 50 official starts per task. Dashes indicate unmeasured results. The development runs above use five resets per task.

| LIBERO suite | Tasks | Seed(s) | Successes / trials | Success rate |
|---|---:|---|---:|---:|
| Spatial | — | — | — | — |
| Object | — | — | — | — |
| Goal | — | — | — | — |
| Long | — | — | — | — |
| **Mean** | — | — | — | — |

## Rollout videos

Reserve one clip per row. Show the exact instruction in the video. [Clip filenames and caption format](docs/videos/README.md).

| Example | Instruction sent to Qwen | Step / start | Video |
|---|---|---|---|
| Familiar task | — | — | Pending |
| Held-out task | — | — | Pending |
| Failure case | — | — | Pending |

## Architecture

![REI-WAM architecture showing the visual trajectory, text memory and state inputs to both action blocks](docs/architecture.svg)

The dimensions and parameter counts below describe the measured run. [Load the measured configuration](#load-the-measured-configuration) before restoring its checkpoints.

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

One shared learned query vector fills 400 positions on the video rotary grid. Each [video block](rei_wam/model.py) keeps observations independent of future queries. Future queries read all the observed tokens, valid text tokens and each other in both directions. The Action DiT receives robot state history directly. State does not enter the video blocks.

$$
[Z_{\mathrm{obs}};\widehat Z_{\mathrm{future}}]=E_\theta([E_{\mathrm{patch}}(I);\mathbf{1}_{400}q_f^\top],KV_L)
$$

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

Initialize fresh LoRA adapters, one future query and the Action DiT. Start a new optimizer. The frozen V-JEPA backbone encodes the four real future frame pairs independently for supervision. The policy receives only the predicted future. Both losses backpropagate through the forecast.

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
| Shared future query | 768 |
| Action DiT including state history | 3,110,407 |
| **Total** | **3,700,999** |

## Run the model

This repository provides the model, a single training update on prepared batches and the sampler. Dataset preparation, the outer training loop and simulator rollouts run separately.

### Load the measured configuration

The source defaults use rank 8, alpha 16 and an Action DiT of width 160 with five self-attention heads. The [run configuration](results/without-predictor/config.json) requires rank 16, alpha 32, width 256 and eight heads. Apply the [configuration patch](results/without-predictor/run-config.patch) once in a clean checkout before constructing the model. It also updates the test expectations for these dimensions.

```bash
git apply --check results/without-predictor/run-config.patch
git apply results/without-predictor/run-config.patch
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
