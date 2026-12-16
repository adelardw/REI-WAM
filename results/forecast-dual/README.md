# REI-WAM · four-suite LIBERO results

**1,362 successes in 2,000 episodes (68.1%)** at the preselected 50,000-update checkpoint. A single policy learned from both cameras and 1,693 demonstrations. All 40 benchmark tasks were in the training corpus. This experiment evaluates task execution on supplied initial states with canonical instructions. One training seed was used.

[Run settings and scores](run.json) · [Evaluation code](../../recipes/evaluate.py) · [Training recipe](../../recipes/README.md)

## Primary evaluation

| Suite | Tasks | Successes | Rate | Failures | Command limit |
|---|---:|---:|---:|---:|---:|
| Spatial | 10 | 375/500 | 75.0% | 125 | 220 |
| Object | 10 | 476/500 | 95.2% | 24 | 280 |
| Goal | 10 | 289/500 | 57.8% | 211 | 300 |
| Long | 10 | 222/500 | 44.4% | 278 | 520 |
| **Overall** | **40** | **1,362/2,000** | **68.1%** | **638** | |

[All episodes](rollouts.csv) · [All tasks](tasks.csv)

The primary protocol uses the 50 supplied initial states per task, 10 settling steps, five Euler evaluations and five executed commands per decision. Success requires the simulator predicate. The 2,000 trials have equal weight. The lowest scores were 2/50 for placing the wine bottle on the rack and 5/50 for putting both moka pots on the stove. Successful episodes on the latter task took a median of 492 commands. The logs do not identify which subtask failed in an unsuccessful episode.

## Checkpoints

[Training logs](training.csv) · [Checkpoints and weight hashes](checkpoints.csv) · [200 development rollouts](development.csv)

| Update | Spatial / 10 | Object / 10 | Goal / 10 | Long / 10 | Total / 40 |
|---|---:|---:|---:|---:|---:|
| 10k | 1 | 0 | 0 | 0 | 1 |
| 20k | 0 | 2 | 1 | 1 | 4 |
| 30k | 5 | 9 | 3 | 2 | 19 |
| 40k | 6 | 10 | 6 | 3 | 25 |
| 50k | 8 | 10 | 7 | 1 | 26 |

Each development evaluation used one simulator reset per training task. Initial observation hashes and action-noise seeds match across checkpoints. From 40k to 50k, 21 starts succeeded at both steps, five only at 50k, four only at 40k and ten at neither. Only 50k has a full 2,000-episode evaluation.

The validation set contains 128 windows from separate LIBERO-90 episodes across 60 tasks. The flow loss averages five fixed interpolation times. The visual loss also includes a clean-action endpoint. The visual weight was calibrated once after 300 updates using training batches. It stayed at 11.10154 thereafter. The plotted training flow MSE averages 40 logged minibatches at 50-step intervals over the preceding 2,000 updates. Training uses random flow times. These populations and time distributions differ.

The training budget covers 1,200,000 window draws with replacement. Replaying the [sampler](../../recipes/train.py) with seed 1912 gives 257,328 distinct windows out of 259,917 eligible windows, excluding the separate calibration batches. The reconstructed counts were 228,437 Spatial, 292,197 Object, 224,468 Goal and 454,898 Long draws. The learning rate reached 10% of its peak at 50k. A single run at this schedule cannot establish an optimal stopping point.

### Earlier Spatial runs

The [earlier single-camera policies](../../HISTORY.md#training-results) each succeeded on 32/40 familiar Spatial starts at 50k. Matching the eight task names in the [earlier split](../predictor/split.json) gives 320/400 successes for the current model. Both proportions are 80%. These were different starts, training sets and policies. In the earlier recipe, 12 of every 24 draws came from Spatial, for a total of 600,000 Spatial draws. The two tasks previously held out are now in training and account for another 55/100 successes. They cannot serve as a transfer test here.

## Paired inference checks

[Matched outcomes](paired.csv) · 40 extra resets on Apple MPS, one per task. The first observations, robot state and initial noise seed match across all three conditions. Every condition uses the same checkpoint and five Euler steps. No episode from this check enters the primary score.

| Inference | Successes | Rate | Gained vs. default | Lost vs. default |
|---|---:|---:|---:|---:|
| Default, execute 5 | 25/40 | 62.5% | — | — |
| Execute 8 | 24/40 | 60.0% | 3 | 4 |
| Reuse the initial forecast, execute 5 | 28/40 | 70.0% | 5 | 2 |

The last condition holds the forecast at its initial flow time within a decision. The expert still receives the current noisy actions and flow time. A new forecast is built after five executed commands. The two-sided exact McNemar p-values are 1.000 and 0.453, respectively. Neither comparison establishes an improvement. The small sample also cannot establish equivalence.

## Offline diagnostics

[Aggregate measurements](offline.csv) · All interventions use the 50k checkpoint. The training sample contains one window from each of 16 different demonstrations per task. The cross-suite sample uses the same 128 LIBERO-90 windows as validation. The offline checks ran in full precision on CPU.

| Metric | Training corpus · 640 | LIBERO-90 · 128 |
|---|---:|---:|
| Copy last observed pair, map MAE | 0.15281 | 0.19257 |
| Initial forecast, map MAE | 0.13444 | 0.19138 |
| Clean expert actions, map MAE | 0.13435 | 0.19131 |
| Permuted expert actions, map MAE | 0.13442 | 0.19137 |
| Predicted / target RMS feature change | 30.0% | 22.1% |
| Default action MSE | 0.16616 | 0.44972 |
| Reuse initial forecast | 0.16164 | 0.44490 |
| Average the four maps | 0.18975 | 0.47987 |
| Reverse map order | 0.24566 | 0.53324 |
| Increase to ten Euler steps | 0.18419 | 0.47046 |

Map MAE compares the four predicted maps with frozen V-JEPA features of future external-camera frame pairs. The copy control repeats features of the last observed pair. The two clean-action probes use flow time 1, rotating the action chunks by one row within each batch of four for the permutation. The normal policy has no access to expert actions. RMS change compares differences of consecutive latent maps. Global errors can miss local object motion.

Action MSE covers the first five commands in standardized units with matched initial noise. Map averaging and reversal intervene at each integration step. Separately, matching different demonstrations within a training task by normalized robot-state history and swapping one camera increased MSE to 0.69636 for the external view and 0.78350 for the wrist view. These changes disrupt camera consistency. None of the offline errors is a simulator success rate.

## Recompute

Run from the repository root with Python 3. The audit uses the standard library. The figures require NumPy and Matplotlib.

~~~bash
python results/forecast-dual/verify.py
python results/forecast-dual/plot.py
~~~

The audit checks episode coverage, paired starts, per-suite totals, logged training averages and the loss formula. The published CSVs contain measurements and hashes. The underlying weights are separate.
