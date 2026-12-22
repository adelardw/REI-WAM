# REI-WAM

**Dual-camera V-JEPA with direct multi-horizon prediction** · 4,882,951 trainable parameters · No separate Predictor

This experimental branch starts from the measured single-camera configuration at `80b863a`. Its LoRA rank is 16 with alpha 32. The two Action DiT blocks use width 256 and eight self-attention heads. The historical configuration patch has already been applied. Previous scores, checkpoints and figures belong to the [single-camera experiment](https://github.com/adelardw/REI-WAM/tree/without-predictor).

This branch adds a shared visual LayerNorm and learned key and value projections to the dual-camera baseline at `c62a69c`. The 1,181,184 additional parameters require training. All 12 V-JEPA blocks read InternVL keys and values. The Action Expert receives language through the visual representations only.

[Full LIBERO results and validation metrics](#results)

## Architecture

1. **Instruction.** Frozen [InternVL3-1B-hf](https://huggingface.co/OpenGVLab/InternVL3-1B-hf) supplies text keys and values from layers 2, 4, …, 24. Each video block reads its corresponding prefix. Text keys retain their original rotary positions.
2. **Observations.** Four synchronized RGB frames per view form 200 tokens per camera. A learned 768-channel vector identifies wrist patches. Both views use the same times and spatial coordinates. Observations can attend to both histories and text, with no access to forecast queries.
3. **Forecast.** A single learned query is repeated at 475 positions. V-JEPA processes all 875 tokens through its 12 blocks once per replan. Future queries attend bidirectionally to the entire sequence and text. Temporal RoPE advances one position per frame pair. Distant queries use actual offsets and the centers of 2 × 2 patch groups.
4. **Action.** Eight noisy 7D action tokens attend to four robot-state tokens and each other. Cross-attention reads only visual tokens. Each action can read 500 tokens in the first block and all 875 in the second. The same visual memory is reused during Euler integration. Robot states bypass the visual encoder.

| Visual memory | Token range | Grid | Action block 1 | Action block 2 |
|---|---:|---|---|---|
| External history | 0–199 | 2 × 10 × 10 | All | All |
| Wrist history | 200–399 | 2 × 10 × 10 | All | All |
| External +2, +4, +6, +8 | 400–799 | 4 × 10 × 10 | One map per action pair | All |
| External +16, +32, +64 | 800–874 | 3 × 5 × 5 | Hidden | All |

### Visual cross-attention

$$
Z = [Z_{\mathrm{obs}}; Z_{\mathrm{future}}], \quad
[K,V] = \mathrm{LayerNorm}(Z) [W_K,W_V]
$$

The expert projects all 875 visual tokens once per replan. The two halves of one linear layer have independent weights. Both action blocks reuse these keys and values across Euler steps. Each block has its own query and output projections and mask. Each of the 12 heads uses 64 channels.

### Action Expert comparison

| Component | This branch | Action-Conditioned 100k |
|---|---|---|
| Trainable expert weights | 4,291,591 | 4,290,056 |
| Text access | Through observation and forecast maps | Through forecast maps |
| Direct observation access | Both camera histories | None |
| Visual keys and values | Shared LayerNorm and bias-free 768 → 1536 projection | LayerNorm and a learned 768 → 1536 projection |
| Distant maps | Same softmax as observations and near maps in block 2 | Separate attention with a learned scalar gate in block 2 |
| Across flow steps | Fixed visual memory | Update forecast using noisy commands and flow time |

Both experts use time-conditioned AdaLN, bidirectional action self-attention with state history, local then global visual attention, and a 7D velocity output. The expert can still read instruction information from observation maps alone. To test whether the forecast affects actions, swap future maps across examples while holding observations, state and noise fixed. Compare against intact forecasts on the same starts. Sensitivity alone does not establish accurate dynamics.

## Supervision

The frozen encoder independently encodes external-camera pairs ending at offsets 2, 4, 6, 8, 16, 32 and 64. Distant targets average 2 × 2 groups of normalized patch features. Only the loss sees the target frames. The loss is flow MSE plus visual MAE over valid patches, averaged per example. A full window has 400 near and 75 distant patches. No extra horizon coefficient or motion objective is used.

```python
# rgb is uint8 [B, 2, 4, 160, 160, 3], external then wrist.
# future_rgb is [B, T, 160, 160, 3], starting at t+1, external only.
# lengths counts real frames within the episode, excluding padding.
observed = policy.observe(rgb)
reader = InstructionReader("assets/internvl3-1b", device=rgb.device)
prefix = reader.prefill(instructions)
targets = future_targets(encoder, future_rgb, lengths)
losses = policy(observed, prefix, states, targets, actions)
losses["loss"].backward()

policy.eval()
chunk = policy.sample(observed, prefix, states, steps=5)
```

The default rollout uses a text-only prefill, as in Action-Conditioned. Reuse this cache while the instruction stays fixed. To condition the text on the latest external frame, call `reader.prefill(instructions, rgb=rgb[:, 0, -1])` at each replan. The reader exports only instruction positions, undoing the constant image offset on rotated keys. Both cameras always feed V-JEPA. Regenerate any old text caches with InternVL.

Supply normalized states [B,4,8] and actions [B,8,7]. Align the first action with the last observed frame. Require eight future frames and supply up to 64 for long-range supervision. The [training step](rei_wam/training.py) retains the original paired batch schedule and handles the validity mask. The trainer runs simulator checks after saving each evaluation checkpoint.

## Training regularization

The Action DiT applies 5% dropout to self-attention and visual cross-attention weights, and 2% after the FFN activation. The last three instruction pairs in the original 24-window schedule share time, noise and photometric factors. Their expert dropout is off to avoid independent masks within a pair. They still contribute gradients with the same per-example weight. Sampling disables dropout and restores the previous mode. Use `policy.eval()` for validation. These settings are experimental.

For augmentation, pass **raw RGB** as the fourth argument of `train_step`. Each window has a 70% chance of receiving brightness, contrast and saturation factors sampled independently from [0.8, 1.2] and held fixed across views and time. Only observations change. Future targets and geometric alignment stay intact. For text-only prefill use the cached prefix. For image-conditioned prefill pass a function so the reader sees the transformed image.

```python
from rei_wam.training import train_step

prefix_fn = lambda frame: reader.prefill(instructions, rgb=frame)
loss = train_step(policy, optimizer, step, rgb, prefix_fn, states, targets, actions)
```

Precomputed patch inputs require explicit `augment=False`. The unaugmented forward example above illustrates the loss only.

### Training protocol

Run `python -m recipes.train ROOT OUT` with the V-JEPA checkout on PYTHONPATH, local weights under ROOT/assets, pinned LeRobot suites under ROOT/source and aligned 160 × 160 RGB streams under ROOT/prepared. The validation streams contain 12 frames per selected episode. The runner requires PyArrow, SciPy, NumPy and FFmpeg. Use a fresh output directory or pass `--resume PATH` for this architecture.

Train from scratch on Spatial, Object, Goal and Long for 100,000 updates with 18 random windows and three matched pairs per update. Hold out LIBERO-90. Evaluate loss on 128 fixed windows from distinct episodes with instructions absent from training. Each window uses one fixed Gaussian noise tensor and one uniform flow time (seed 2027). Warm up both AdamW parameter groups linearly from 6e-6 on step one to 1.41e-4 on step 20,000, then decay with a cosine to 6e-5 at 100k. Training starts with a fresh optimizer and freshly initialized trainable weights.

At 50k, 60k, 70k, 80k, 90k and 100k, report Flow MSE and visual MAE separately and run 40 seeded development rollouts on familiar tasks. Each task uses one reset, five Euler steps and five executed commands per replan. The simulator preflight checks one chunk before training without recording a score. Development SR and LIBERO-90 offline loss measure different outcomes. Full benchmark rollouts require separate evaluation. The simulator uses the LIBERO checkout under ROOT/assets/libero-sim and an EGL-enabled environment.

## Checks

Run `python -m unittest discover -s tests -v`. The optional CPU check uses local InternVL and V-JEPA weights plus the first LIBERO-Spatial episode. Install the requirements, NumPy, PyArrow and FFmpeg. Under the assets directory provide `vjepa2/` (upstream code), `vision/model.safetensors`, `internvl3-1b/` and `dataset/libero_spatial/` in LeRobot v3 format.

```bash
PYTHONPATH=assets/vjepa2 python check_libero.py assets
```

This checks gradients, wrist sensitivity and sampling with one and five Euler steps. It performs no optimizer updates.

## Results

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

### Direct training and validation

The 100k checkpoint succeeded on 32/40 development resets (80%) and 1,450/2,000 supplied starts (72.5%). Development uses one seeded reset per task. The complete comparison above uses a separate cohort. All four suites were used for training.

| Step | Train Flow MSE | Val Flow MSE | Val video MAE | Val loss | Spatial /10 | Object /10 | Goal /10 | Long /10 | Dev SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50k | 0.26703 | 0.51525 | 0.20322 | 0.71847 | 8 | 7 | 5 | 0 | 20/40 (50%) |
| 60k | 0.24817 | 0.50088 | 0.20293 | 0.70380 | 7 | 10 | 7 | 1 | 25/40 (62.5%) |
| 70k | 0.23690 | 0.49303 | 0.20238 | 0.69541 | 9 | 6 | 8 | 2 | 25/40 (62.5%) |
| 80k | 0.23251 | 0.48294 | 0.20146 | 0.68440 | 7 | 9 | 7 | 4 | 27/40 (67.5%) |
| 90k | 0.21382 | 0.49931 | 0.20133 | 0.70064 | 7 | 9 | 8 | 5 | 29/40 (72.5%) |
| 100k | 0.22622 | 0.49468 | 0.20161 | 0.69630 | 9 | 10 | 7 | 6 | 32/40 (80%) |
| 110k | 0.21192 | 0.50538 | 0.20141 | 0.70679 | 9 | 9 | 7 | 5 | 30/40 (75%) |

Training Flow MSE averages 40 logged minibatches over the last 1,000 updates. Validation uses 128 fixed windows from distinct LIBERO-90 episodes across 60 tasks, with one fixed noise and time draw per window. No validation instruction string appeared in training. The lowest observed validation Flow MSE occurred at 80k. The 100k value was higher, with a decrease from 90k. The other recipes used different loss definitions and evaluation sampling.

**110k** is a separate continuation from 100k with AdamW state retained and LR fixed at 6e-5. We stopped it after the 110k evaluation. A fresh 160k schedule with 32k warmup is in progress and has no validation results in this snapshot. No full 2,000-trial score is available for either extension.

[Training trace](results/direct/training.csv) · [Validation metrics](results/direct/development.csv) · [All 280 development episodes](results/direct/dev-episodes.csv) · [Action diagnostics and LIBERO-Plus](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch#evaluation) · [Context diagnostics](https://github.com/adelardw/REI-WAM/tree/experiment/context-conditioned#evaluation)
