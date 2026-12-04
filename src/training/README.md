# Shared Training Framework V0

Member 5's shared TensorFlow training framework (`src/training/`) provides the
common training loop, optimizer/schedule builders, resumable checkpointing, and
run-record persistence/validation for the project.

## Components

- `src/training/trainer.py` (`Trainer`, `TrainerConfig`): fixed-step training loop
  with `train_batch_transform` augmentation hook, periodic validation, early
  stopping, rolling + best-validation checkpointing, JSONL metric history, and
  cumulative timing/hardware/GPU-memory tracking. It never loads TEST data.
- `src/training/optimizers.py` (`build_optimizer`, `build_optimizer_from_config`):
  factories for the five study optimizers (`sgd`, `rmsprop`, `adam`, `adamw`,
  `nadam`) with Keras defaults preserved (`sgd` defaults to Nesterov momentum
  `0.9`). Does not modify Member 1's custom AdamW implementation.
- `src/training/scheduler.py` (`build_learning_rate_schedule`,
  `build_schedule_from_config`): step-based `constant`, `cosine`, and
  `exponential` schedules integrated with Keras optimizers.
- `src/training/checkpoint.py` (`CheckpointStore`): `tf.train.Checkpoint` store
  saving `model`, `optimizer` (including schedule iteration state),
  `trainer_state` (`global_step`, `epoch`, `best_value`, `best_step`,
  `bad_validations`), `tf.data` iterator state, and optional `extra_trackables`.
- `src/training/run_record.py` (`RunRecorder`, `validate_run_record`,
  `load_run_record`): atomic JSON run-record persistence, resume validation,
  cumulative training time tracking, and schema validation.

## Minimal API

```python
from src.training.optimizers import build_optimizer
from src.training.scheduler import build_learning_rate_schedule
from src.training.trainer import Trainer, TrainerConfig

schedule = build_learning_rate_schedule(
    "cosine",
    initial_learning_rate=1e-3,
    total_steps=1000,
)
optimizer = build_optimizer("adam", learning_rate=schedule)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    train_dataset=train_dataset,
    validation_dataset=validation_dataset,
    train_step_fn=train_step,
    eval_step_fn=eval_step,
    config=TrainerConfig(
        run_id="example-run",
        max_steps=1000,
        validation_interval_steps=100,
        study="example",
        model_name="my_model",
    ),
)
record = trainer.fit()
```

`train_step_fn(model, optimizer, batch)` applies one training update and returns
a mapping of scalar metrics. `eval_step_fn(model, batch)` returns validation
metrics.

By default, checkpoints go under `~/.cache/cse473/checkpoints`, outside the Git
checkout. For project runs on Colab, pass a checkpoint directory on persistent
Google Drive storage so a session restart does not lose weights, optimizer
state, or dataset iterator position.

## Smoke run on the team's real dataset

From the repository root, using the processed NPZ array and TRAIN/VAL index
files (`.csv`, `.npy`, or `.npz`):

```text
python -m src.experiments.framework_smoke \
  --dataset path/to/subset_64.npz \
  --train-indices path/to/train_indices.csv \
  --val-indices path/to/val_indices.csv \
  --output-root path/to/temp_outputs \
  --checkpoint-root path/to/temp_checkpoints
```

The smoke runner:

1. Loads a small deterministic sample from TRAIN and VAL only (never TEST).
2. Validates the `(N, 64, 64, 3)` shape, integer labels `0..9`, split
   disjointness, and converts `uint8` `[0, 255]` pixels to `float32` in `[-1, 1]`
   matching the ICD contract.
3. Trains a tiny classifier with a cosine learning-rate schedule and Adam.
4. By default (`--verify-resume`), interrupts mid-run, resumes from the saved
   checkpoint, completes training, validates the JSON run record, and reloads
   the best checkpoint into a fresh model.

## Unit tests

```text
python -m pytest tests/test_training_framework.py -v
```
