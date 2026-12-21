# REI-WAM · Action input control

**Training deferred. No control checkpoint or control scores are available.** Compare with [Action-Conditioned](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch). The results inherited from that branch are historical and do not measure this control.

## Question

Does the forecast benefit from seeing the candidate commands? This control retains the two-camera encoder, instruction prefix, state, time gate, slot embeddings, attention masks, command projection and 768-dimensional forecast interface. We replace the eight standardized commands with zeros at the Predictor input. The Action Expert still receives the noisy commands. The number of parameters is unchanged, although the input projection weight now gets zero task gradient.

$$
Z_\tau=P(C,S,0,\tau),\qquad v=D(A_\tau,\tau,Z_\tau,S).
$$

The predictor may still change with flow time. This differs from the [Context-Conditioned model](https://github.com/adelardw/REI-WAM/tree/experiment/context-conditioned), which predicts once and uses a 384-dimensional interface.

## Reference results only

The [Action 100k reference](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch) achieved 89.25% on 2,000 familiar starts and 14.94% on 4,350 LIBERO-90 starts with unseen wording. [Context 100k](https://github.com/adelardw/REI-WAM/tree/experiment/context-conditioned) achieved 85.20% and 12.28% under the same five-step protocol. Their training recipes differ. Neither result identifies the effect of zeroing the command input. The [paired transfer estimates](https://github.com/adelardw/REI-WAM/blob/experiment/multiscale-scratch/results/paired-transfer/effects.csv) describe the two reference policies.

## Evaluation

Use matched starts and noise seeds, five Euler steps and five executed commands. Compare paired changes on familiar tasks and the 87 LIBERO-90 tasks with new instruction strings. LIBERO-90 also supplies validation windows. Report task uncertainty separately from variation across training seeds. Validation uses a random time per window and includes masked far targets and the clean endpoint term. The training recipe retains its own visual weight calibration.

| Training seed | Updates planned | Familiar SR | LIBERO-90 SR | New instructions SR |
|---|---:|---:|---:|---:|
| 1912 | 100,000 | — | — | — |
| 1913 | 100,000 | — | — | — |
| 1914 | 100,000 | — | — | — |

The commands below describe the proposed first run. Use a fresh output directory for each seed.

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
export OUT="$PWD/runs/action-input-control"
export BUDGET=multiscale-scratch PROTOCOL=openpi MICRO=12 DEVICE=cuda
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m recipes.prepare --download --root "$ROOT" --out "$PREPARED"
python -m pytest -q
bash recipes/run.sh
~~~

Optimizer state is saved after the first update, at calibration and every 250 steps. Reuse this run directory for a compatible resume. The launcher checks the frozen backbones, data and settings before training.
