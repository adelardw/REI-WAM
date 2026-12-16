# LIBERO training and evaluation recipes

The [completed four-suite run](../results/forecast-dual/README.md) trained one REI-WAM policy from fresh LoRA and head weights. It used both camera views from all four suites and the original demonstrations' instructions. It evaluated a fixed final checkpoint on all 2,000 official starts. This combines the joint data setup used by several open models with the REI-WAM compute budget.

## Multiscale training from scratch

Use `BUDGET=multiscale-scratch` and an empty output directory. This recipe keeps the pretrained V-JEPA and InternVL backbones frozen. It initializes the adapters, Predictor, action expert, optimizer and schedule at step zero. The first validation runs at 10,000 updates. See the [launch instructions](../README.md#run-the-experiment) for the full setup.

## Which settings transfer?

The following flags select **adapted training budgets** for the same REI-WAM architecture. The reported experiment used the first row. Pick one budget per output directory. Running additional budgets consumes additional compute.

| BUDGET | Data | Updates | Global batch | Peak LR | Schedule and time sampling |
|---|---|---:|---:|---|---|
| `rei` | All four | 50,000 | 24 | 1e-4 LoRA, 2.2e-4 heads | 300 warmup, cosine to 10%, uniform |
| [`vjepa-policy`](https://arxiv.org/html/2609.37250v1) | All four | 21,360 | 128 | 1e-4 | 5% warmup, cosine, [reflected and clipped Beta](https://github.com/breez3young/VJEPA-Policy/blob/release/src/vjepa_policy/models/action_expert.py#L264-L267) |
| [`openpi05`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py#L690-L710) | All four | 30,000 | 256 | 5e-5 | 10,000 warmup, flat, reflected Beta |
| [`smolvla`](https://arxiv.org/html/2506.01844v1) | All four | 100,000 | 64 | 1e-4 | [LeRobot optimizer](https://huggingface.co/lerobot/smolvla_libero/blob/main/config.json), 1,000 warmup and cosine to 2.5e-6 at 25,000, reflected Beta |
| [`fastwam`](https://github.com/yuantianyuan01/FastWAM/blob/main/configs/task/libero_uncond_2cam224_1e-4.yaml) | All four | 20,300 | 128 | 1e-4 | Ten shuffled epochs over eligible windows, 16 × 8 effective batch, drop incomplete batches, cosine, REI time |
| [`oft`](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md) | One suite via `SUITE` | 150,000 | 64 | 5e-4 | Spatial budget, [tenfold drop after 100,000](https://github.com/moojink/openvla-oft/blob/main/vla-scripts/finetune.py#L867-L872), REI time |

All budgets use gradient accumulation on one device. The pretrained backbones, observed history, 160-pixel resolution, eight-command horizon, joint losses, calibration and per-dataset standardization stay specific to REI-WAM. Two additional clean visual rows are used for batch 24. Other batches round the same proportion. The [training code](train.py) calibrates after warmup or at step 300, whichever comes later.

- [V-JEPA Policy](https://arxiv.org/html/2609.37250v1) uses a frozen encoder and predicts longer chunks. Here the video adapters are trainable and the forecast depends on the evolving action chunk.
- [OpenPI](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py#L183-L186) and [SmolVLA](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/smolvla/modeling_smolvla.py#L561-L565) sample the **noise fraction**. We transform it into the clean fraction used by REI-WAM. The primary run uses continuous uniform time and the architecture retains the multiplier on action attention. We do not import OpenPI EMA, its pretrained action model or its normalization.
- [Fast-WAM](https://github.com/yuantianyuan01/FastWAM/blob/main/configs/data/libero_2cam_lerobot_v30.yaml) uses its own data export, longer videos and a generative video objective. Its budget here applies to the REI windows and model.
- [OFT](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md) uses L1 regression, rank 32 and image augmentation. We retain REI flow matching, rank 16 and full frames. The original OpenVLA single-suite data pipeline remains in [benchmark](../benchmark/README.md) for historical checkpoints.

## Evaluation protocols

| PROTOCOL | Trials per task | Actions before replan | Euler steps | Spatial / Object / Goal / Long command limit |
|---|---:|---:|---:|---|
| [`openpi`](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py) | 50 | 5 | 5 | 220 / 280 / 300 / 520 |
| [`openvla`](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py) | 50 | 1 | 5 | 220 / 280 / 300 / 520 |
| [`oft`](https://github.com/moojink/openvla-oft/blob/main/experiments/robot/libero/run_libero_eval.py) | 50 | 8 | 5 | 220 / 280 / 300 / 520 |
| [`smolvla`](https://arxiv.org/html/2506.01844v1) | 10 | 1 | 10 | [280 / 280 / 300 / 520](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/envs/libero.py#L81-L84) |
| [`openwam`](https://github.com/OpenWAM-Official/OpenWAM/blob/main/benchmarks/libero/README.md) | 50 | 5 | 5 | 600 / 600 / 600 / 700 |

The named protocols transfer a subset of evaluation rules. All use the same local LIBERO simulator, action interface, ten settling steps, independent environment per start and deterministic per-trial noise. The SmolVLA profile combines the paper's one-command control loop and ten trials with LeRobot's episode limits. The OpenWAM profile transfers its longer horizons and trial count while retaining REI inference. A published checkpoint can use a different execution horizon from its paper. Never combine scores from different rows in one mean.

With [environment variables from setup](../README.md#run-the-experiment), evaluate an existing REI run under another protocol without retraining.

~~~bash
python -m recipes.evaluate --assets "$ASSETS" --root "$ROOT" --prepared "$PREPARED" \
    --run "$OUT" --step 50000 --protocol oft
~~~

An optional `--reverse` evaluation reverses the order of the four future maps before each Action DiT call. It preserves action noise, observations, simulator starts and the forecast computation. Subsequent observations can diverge once the commands change. A score drop tests sensitivity to map order. It does not by itself establish accuracy of predicted physics.

## Decisions after review

- Keep the time multiplier for a shared initial scene forecast on the first solver call. The action expert still receives noise. At intermediate flow times the multiplier attenuates both noise and action differences. No improvement in success follows from this property alone.
- Keep the temporal difference term in the supervision while passing complete maps to the expert. Clean actions are restricted to extra visual examples. Both loss paths reach the Predictor and LoRA. One demonstration per state cannot demonstrate coverage of alternative routes.
- Reviewers disagreed about adding rewrites to training. This run reserves them for a separate, paired diagnostic because the primary comparison uses canonical task instructions. The previous probe informed the design and stays in the [historical record](../HISTORY.md).
- Changes to cameras, task coverage, training and architecture occur together. This experiment measures the resulting policy. It cannot isolate the effect of the Predictor, gating or text attention.

## Reproducibility

The preparation command checks [source hashes](dataset.json). On each launch the runner fingerprints the decoded images, cached text and frozen V-JEPA weights. It refuses incompatible output directories. Each rollout is linked to the checkpoint hash from validation and records the canonical name, prompt, task order, simulator start index, seed, device, horizon and action cadence. The official task ordering is resolved by name. Dataset indices can differ.

The local CPU checks covered two optimizer updates with resume, all 128 validation windows, an eight-batch calibration dry run, the official 50 initial states in each of 40 task files, and five executed commands on one sample start per suite. These checks are for implementation correctness. They provide no benchmark score.
