# Context-Conditioned REI-WAM

Use the [branch setup](../README.md#run-the-experiment) with `BUDGET=multiscale-full-48` and `MICRO=24`. Never resume an action-conditioned checkpoint into this architecture.

- [Data](data.py) selects 128 windows from different LIBERO-90 episodes. [Batches](batches.py) prepares camera histories, robot states and masked future targets.
- [Training](train.py) optimizes the video adapters, predictor and action expert. Validation samples one time and noise tensor per window. Far targets enter the same visual objective as training.
- [Evaluation](evaluate.py) uses simulator success and stores the seed, checkpoint hash, state fingerprint and action cadence for each trial. The development protocol has one reset per familiar task. The full protocol uses 50 supplied initial states per task.
- [Protocols](protocol.py) retains historical budget definitions. The branch results use only the configuration above.

For the deployed revision, historical reporting and selection criteria, see the [results](../README.md#evaluation) and [research plan](../RESEARCH_PLAN.md).
