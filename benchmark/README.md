# LIBERO-Spatial evaluation

Three experiments answer different questions. Their success rates should stay in separate tables.

| Experiment | Training tasks | Test starts | What the score measures |
|---|---|---|---|
| Predictor development | 8 Spatial + 9 Goal | 5 resets for each of 10 Spatial tasks, repeated at each checkpoint | Progress on 8 familiar and 2 withheld tasks |
| Prompt robustness | Same model at step 40,000 | 5 new resets per Spatial task × 3 instructions | Sensitivity to wording on the same scenes |
| Full Spatial | All 10 Spatial tasks only | 50 official LIBERO states per task × 3 evaluation seeds | Performance across the standard suite |

## References and scope

[OpenVLA, Appendix E](https://arxiv.org/html/2406.09246v3) evaluates independent suite policies on the original initial states. Its cleaned Spatial training set contains 432 successful demonstrations after replay filtering and no-op removal. The [OpenVLA evaluation code](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py) specifies the episode budget. The paper reports the following Spatial results.

| Reference | Spatial success | Training context |
|---|---:|---|
| Diffusion Policy | 78.3% | Single suite, trained from scratch |
| Octo | 78.9% | Single suite, fine-tuned |
| OpenVLA | 84.7% | Single suite, rank-32 LoRA |
| [OpenVLA-OFT](https://arxiv.org/html/2502.19645v2) | 97.6% | Two cameras, proprioception, chunked L1 regression |

These are published reference scores. No baseline was rerun here. In particular, [the OFT recipe](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md) uses 150,000 Spatial updates, a global batch of 64, two views and eight open-loop actions. We use the OpenVLA demonstration set and evaluation design while retaining REI-WAM's own training objective and input history. The extra state input, previous frames, pretraining, action execution horizon, software versions and compute budgets differ. Report the full-suite score with those qualifications. This protocol does not measure transfer to unseen tasks or the four-suite average.

## Prompt robustness

The selected model achieved the same familiar-task count as the final checkpoint with lower validation loss. The [30 instructions](prompts.json) include the canonical prompt, a concise paraphrase and a destination-first paraphrase for each task. Each prompt still specifies the bowl, its source and the plate. The simulator always uses the canonical task and success condition. Only Qwen sees the rewrite.

Each scene uses the same reset seed and flow-noise stream for all three variants. The seed is 8,042,517 + 100 × task ID + trial index. Recreate the environment for every rollout, stabilize for ten steps, hash the initial RGB image and stop on a mismatch. A preliminary run with a reused simulator failed this check on the drawer task and was discarded in full. Count only complete triples. These are 50 paired starts. The two paraphrases are manually written templates, so conclusions are limited to these rewrites.

Each cell below counts successes out of five starts. Tasks 3 and 8 were held out. The original task identifiers and exact prompt texts appear in [the recorded trials](../results/predictor/prompts.jsonl).

| ID | Bowl location | Original | Short | Destination first |
|---:|---|---:|---:|---:|
| 0 | Beside cookie box | 4 | 0 | 0 |
| 1 | In top drawer | 5 | 0 | 2 |
| 2 | On ramekin | 4 | 0 | 0 |
| 3 | On stove | 0 | 0 | 0 |
| 4 | Between plate and ramekin | 2 | 0 | 2 |
| 5 | On cookie box | 4 | 5 | 3 |
| 6 | Beside plate | 3 | 1 | 2 |
| 7 | Beside ramekin | 4 | 0 | 0 |
| 8 | Center of table | 0 | 0 | 0 |
| 9 | On wooden cabinet | 4 | 2 | 0 |

Among 40 familiar starts, 23 successes became failures under the short prompt and one failure became a success. The destination-first wording lost 22 successes and gained one. Both templates also change vocabulary, so this test does not isolate word order. All 50 starting images were distinct and none had the same image hash as a development rollout.

### Reproduce the prompt test

Use the [backbone setup](../HISTORY.md#load-the-backbones). Install the simulator dependencies from [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) in a compatible environment. The local evaluation used PyTorch 2.13.0 with MPS, NumPy 1.26.4, robosuite 1.4.1, MuJoCo 3.3.2 and Pillow 12.0.0. Use the same processor for all variants.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git assets/libero-sim
git -C assets/libero-sim checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python benchmark/evaluate.py --assets assets --device mps \
  --config results/predictor/config.json --weights "$CHECKPOINT_DIR/step-40000/model.pt" \
  --output prompts.jsonl
```

The trainable weights are stored separately. Check their [SHA-256 digests](../results/predictor/SHA256SUMS) before loading. The JSONL output records each completed attempt and supports resuming with the same configuration. Use a new output file for a different checkpoint, seed or protocol.

## Full Spatial training and evaluation

1. Start from the frozen pretrained Qwen and V-JEPA backbones with freshly initialized rank-16 LoRA, Predictor, Action DiT and optimizer. Use the [OpenVLA RLDS release](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551/libero_spatial_no_noops/1.0.0). The 16 shards contain 432 episodes, 52,970 frames and 49,514 eligible eight-step windows. The RLDS RGB images are already upright. Convert raw gripper values to the policy convention. All 432 state and action sequences matched the earlier LeRobot export by hash after conversion and episode alignment.
2. Sample 24 windows per update with seed 1912, using six microbatches. Share one random 152 × 152 crop across each 160 × 160 clip, including targets. Resize back to 160 × 160. Use a center crop at inference. Train with flow MSE plus feature MAE, AdamW, 300 warmup steps and cosine decay for 50,000 updates. Save resumable state every 250 steps.
3. Every 10,000 updates run 50 development rollouts on separate random resets. All Spatial demonstrations are used for training, so an auxiliary loss is measured on 144 reserved Goal windows. This is cross-suite loss. It is not an in-domain estimate or a selection criterion.
4. Evaluate the preselected final checkpoint with the original prompts and the 50 supplied initial states per task. Allow 10 settling steps and 220 policy steps. Execute four of eight commands, then observe again. Use evaluation seeds 7, 11 and 19. Each task and start gets a reproducible noise stream. The three seeds share the same 500 physical initializations. Report each rate and their mean. The standard error over seeds describes sampling variation for one trained model.

The commands below assume a CUDA environment, including the LIBERO dependencies, tfrecord 1.14.6, protobuf 5.29.5, crc32c, OpenCV and PyArrow. The auxiliary Goal check expects the [pinned Goal parquet and main camera video](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179/libero_goal) under assets/dataset/libero_goal. Set GOAL_RGB to the decoded main-camera RGB file in dataset order, unsigned bytes with shape (frames, 160, 160, 3). The training and official evaluation data are independent of Goal.

```bash
hf download openvla/modified_libero_rlds --repo-type dataset \
  --revision 6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551 \
  --include 'libero_spatial_no_noops/1.0.0/*' --local-dir data
python benchmark/prepare.py data/libero_spatial_no_noops/1.0.0 prepared
export ASSETS="$PWD/assets" CACHE="$PWD/qwen-cache"
python benchmark/prefill.py --qwen "$ASSETS/qwen" --cache "$CACHE"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export GOAL_RGB="$PWD/libero-goal-main-rgb-160.bin"
ffmpeg -nostdin -i "$ASSETS/dataset/libero_goal/videos/observation.images.image/chunk-000/file-000.mp4" \
  -map 0:v:0 -vf scale=160:160:flags=bilinear -fps_mode passthrough -f rawvideo -pix_fmt rgb24 "$GOAL_RGB"
bash benchmark/run.sh
```

[The report](report.py) verifies the checkpoint hash, prompts, seeds and all task/state pairs before calculating the official mean. The three official runs are deferred until all development checks finish.
