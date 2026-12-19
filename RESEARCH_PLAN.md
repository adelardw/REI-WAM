# REI-WAM research plan

The first decision is which forecasting design to carry forward. Both variants predict future visual features and use those features to generate actions. Only one accepts candidate actions as forecast inputs.

## Branches and evidence

| Design | Branch | Forecast |
|---|---|---|
| Action-Conditioned | [experiment/multiscale-scratch](https://github.com/adelardw/REI-WAM/tree/experiment/multiscale-scratch) | Updates the predicted maps as the action chunk changes. |
| Context-Conditioned | [experiment/context-conditioned](https://github.com/adelardw/REI-WAM/tree/experiment/context-conditioned) | Predicts the maps once and reuses their keys and values. |

Keep each new model change on a separate branch with its own code, configuration, metrics, limitations and checkpoint identifiers. Keep historical results attributed to their original model. After selection, open one PR from the selected branch into main. Retain the other branch. No automatic merge.

## 1. Complete both runs and compare their checkpoints

- Finish the existing training and matched rollouts. Preserve the original reports and label corrected offline measurements separately.
- Use the 100k checkpoints for the primary comparison. Report 80k versus 100k and the sampling-step analysis separately. Use the same camera processing, instructions, start indices, noise seeds, five Euler steps and five executed commands. Check initial observation and robot state hashes.
- Report all 2,000 official starts on the four familiar suites and all 4,500 LIBERO-90 starts per checkpoint. Keep the 87 tasks with unseen instruction strings separate from the three with familiar wording. Index tasks by scene and task ID, since different tasks can share the same instruction.
- LIBERO-90 has already been used for monitoring. Disclose that history. Keep development, transfer and familiar-task scores separate. Compare validation loss and rollout success on matched tasks where feasible.
- Report paired changes, successes gained and lost, task-level results and 95% intervals resampling tasks with all their starts. A single training seed cannot establish training variability.

## 2. Select a candidate

Prioritize transfer to new instructions. Compare the paired success rate on the 87-task subset first, then the familiar suites and robustness. Report trade-offs directly. If transfer is inconclusive, favor the cheaper design only when its measured performance is practically comparable. Agree on a tolerable loss of success before any non-inferiority claim. Leave the choice open if the evidence conflicts.

The two runs differ in batch size, learning rates, warmup, regularization and latent interface. Equal step counts give different sample budgets. Compare Action-Conditioned 100k to Context-Conditioned 50k as a secondary exposure-matched check (2.4 million windows each). This comparison selects a recipe. To isolate action conditioning, change only that path in a matched training control.

## 3. Check what the forecast contributes

- Restore an identical simulator state for two feasible action chunks and execute both. Encode each realized future with the frozen target encoder. For the action-conditioned model, test whether each candidate predicts its own outcome more accurately than the alternative. Use clean actions at the supervised endpoint and report noisy-flow checks separately. At zero flow time the action gate is closed by design.
- The context-only forecast is independent of the candidate. Use it as a reference. Evaluate both models against copying the last observation on near and far horizons.
- Test whether the policy uses its forecast. Compare intact forecasts with time-reordered maps and matched swapped maps, keeping state, instruction, noise and other inputs fixed. Check changes in rollout success. Report possible distribution shifts caused by interventions.
- A sensitivity test alone cannot establish accurate physical consequences. A useful policy can predict a likely future without supporting counterfactual planning.

## 4. Robustness and efficiency

Evaluate the frozen candidates on LIBERO-Plus with identical protocol and instruction version. Add LIBERO-PRO if feasible. Separate directly rerun baselines from published numbers and document task suites, initialization, action cadence, pretraining and simulator differences. Measure one versus five Euler steps, wall-clock latency at batch one, peak memory, total and trainable parameters and training GPU-hours on identified hardware.

## 5. Confirm the result before submission

Run the selected recipe across independent training seeds. Prioritize a matched action-conditioning ablation, then the predictor and language-conditioning controls. Reserve a fresh evaluation set for confirmation. Report negative results and publish reproducible code and aggregate metrics. Consider a second simulator after the main comparisons. New paid runs require a separate budget decision.
