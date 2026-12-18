# Shared Training Framework

Member 5's shared TensorFlow training framework (`src/training/`) provides the
common training loop, optimizer/schedule builders, resumable checkpointing, and
run-record persistence/validation for the project.

## Components

- `src/training/trainer.py` (`Trainer`, `TrainerConfig`): fixed-step training loop
  with `train_batch_transform` augmentation hook, periodic validation, early
  stopping, rolling + best-validation checkpointing, JSONL metric history, and
  cumulative timing/hardware/GPU-memory tracking. An optional `table_id` tags
  the run record for deterministic table generation. It never loads TEST data.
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
        table_id="2.1",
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

## Framework V1 table integration

`TrainerConfig.table_id` is an optional string such as `"1.2"` or `"2.1"`.
The trainer stores it in the JSON run record; existing records without this
field remain valid. After runs have written records to `results/runs/`, rebuild
the CSV outputs from the repository root with one command:

```text
python -m src.tools.make_tables
```

The script writes `results/tables/all_runs.csv` and one CSV per report table.
It accepts both Member 5 schema-v1 records and the VAE study's `run_name` /
`metrics_val` records. An explicit `table_id` takes priority; known study names
are also recognized. VAE settings runs produce the team's `table_1_2_vae_settings.csv`
format and use `results/vae_selected.json` to mark the selected run. Other
studies are grouped by their names. Failed and abandoned runs remain in the
generated ledger so they are not silently lost. Nested fields are preserved as
dotted CSV columns.
Use `--runs-dir`, `--output-dir`, or `--selected-vae` to point at alternate
files. The script does not invent missing results; Table 1.2 appears after VAE
run records are saved under a recognized VAE study name or with
`table_id="1.2"`.

## ResNet-type classifier

`src/models/classifiers/resnet.py` provides
`build_resnet_classifier(input_shape=(64, 64, 3), num_classes=10)`. It builds a
ResNet-18-type model from random initialization, tuned for small 64x64 images.
It expects RGB images normalized to `[-1, 1]` and returns logits, with no
softmax. The optional `blocks_per_stage=(1, 1, 1, 1)` setting makes a smaller
model for smoke tests; the default uses two basic blocks in each of four stages.
No pretrained weights are loaded.

### Member 5's Milestone 1 trials

`configs/resnet_trials.yaml` freezes three 100%-TRAIN learning-rate trials
(`3e-4`, `1e-3`, and `3e-3`). They share AdamW weight decay `1e-4`, cosine
decay, the classifier augmentation used by the other M1 models, VAL-loss early
stopping, a 4,500-step ceiling, and seed 42. The runner reads TRAIN and VAL
only; it never opens TEST. Each run writes a JSON record, JSONL history,
effective YAML config, and best `.weights.h5` file with its SHA-256 in the
record.

On a Colab GPU, mount Drive and run from the repository root, replacing the
Drive folder if your copy is in a different location:

```text
python -m src.experiments.run_resnet_trials --all \
  --npz-path "/content/drive/MyDrive/CI images/subset_64.npz" \
  --splits-dir "/content/drive/MyDrive/CI images" \
  --runs-dir "/content/drive/MyDrive/CI Project Checkpoints/M5_resnet/runs" \
  --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/M5_resnet/checkpoints"
```

If a Colab session stops, rerun the same command with `--resume`. Finished
trials are skipped; unfinished trials resume from their saved checkpoint. Copy
the three JSON, JSONL, and effective YAML files into `results/runs/` after the
GPU runs finish, and keep the weights in Drive.

### Week 11 run-record audit

From the repository root, run:

```text
python -m src.tools.verify_m1_runs
```

The command writes `results/docs/member5_m1_verification.md`. It checks the 44
VAE, probe, supervised, fine-tuning, and six 10%-label run records already in
the branch, reports missing or malformed records, and lists the three ResNet
trials as pending until their run records are copied in.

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
python -m pytest tests -v
```
