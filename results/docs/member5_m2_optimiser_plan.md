# Member 5: Milestone 2 optimiser study plan

Owner: Member 5 (Training Framework & Optimisers, README section 6).
Study: README section 8.2. Runner: `src/experiments/run_optimizers.py`.
Config: `configs/optimizers/sweep.yaml`.

> **Status: BEST CLASSIFIER LOCKED 2026-12-21 - efficient_cnn.**
> No sweep runs have been run yet; stage 1 (25 runs) is next, in
> Colab (exact runbook in section 4b).
>
> **Lock announcement (2026-12-21):** all three classifier trial
> sets are in `results/runs/` on `Milestone2` and protocol-compliant
> (seed 42, batch 128, flip + 0.1 translation, max 4,500 steps, VAL
> early stopping patience 5 on val_loss, 11,031 train / 1,225 val).
> By the agreed rule (best VAL macro-F1) the winner is Member 4's
> efficient CNN: `effnet_t08_lr3e-3_nose`, VAL macro-F1
> **0.7817014044**, accuracy 0.7755102041, 476,362 params,
> best_step 2880, settings width_mult 1.0, dropout_rate 0.2,
> drop_connect_rate 0.1, **se_ratio 0.0** (SE disabled),
> hidden_units 0; trial optimiser AdamW lr 0.003, wd 0.0001,
> cosine alpha 0.01. Her other trials: t01 0.6910, t02 lr3e-3
> 0.7713, t03 lr3e-4 0.6734, t04 w125 0.6579, t05 lr5e-3 0.7560,
> t06 lr3e-3_w125 0.7627, t07 lr3e-3_drop0.3 0.7561.
> ResNet best `resnet_t02_lr1e-3` 0.7751; ViT best
> `vit_t04_patch4` 0.6365. **Honest caveat:** the margin over
> ResNet is only 0.0066 macro-F1 from a single seed - within
> plausible seed noise. The lock follows the agreed rule; the
> report must state the small margin and single-seed basis.
> `configs/optimizers/sweep.yaml` now has
> `classifier: efficient_cnn` with the exact t08 settings; the
> frozen LR grids/key settings are untouched.
>
> Table 2.1 generated 2026-12-21 from the real records
> (`results/tables/table_2_1_classifiers.csv` + `.md`, via
> `collect-table-2-1`; selector confirms DECIDED efficient_cnn).
> Advanced-classifier rows:
> efficient CNN 0.7817 / acc 0.7755 (8 trials, selected
> `effnet_t08_lr3e-3_nose`), ResNet 0.7751 / acc 0.7682 (3 M1
> trials reused, `resnet_t02_lr1e-3`), ViT 0.6365 / acc 0.6367
> (7 trials, `vit_t04_patch4`), plus the M1 classifier rows and
> the pretrained reference (0.9375, not eligible).
>
> Updates, 2026-12-21:
>
> - **Team decision:** the Milestone 1 ResNet trials count as the
>   ResNet entry for Table 2.1. No fresh Milestone 2 ResNet trials
>   are required for that table. Best ResNet entry:
>   `resnet_t02_lr1e-3`, lr 1e-3, VAL macro-F1 0.7751. That is the
>   current entry to beat, not the final best-classifier decision.
> - **Dataset/splits located:** Member 1's Drive folder "CI images"
>   (https://drive.google.com/drive/folders/1dEdKaw2EmtKL5LI5XAMzP69JPLjjSx5l)
>   contains `subset_64.npz` (127.6 MB), `train_indices.csv`,
>   `val_indices.csv`, `test_indices.csv`,
>   `labelled10pct_indices.csv` and `rejected.csv`. The sweep is no
>   longer blocked on data. (An earlier link from Member 1 was
>   `fid_real_stats_train.npz` - FID real-image statistics for TRAIN,
>   useful for generation/FID work, but it is not the dataset and not
>   the splits; do not use it as sweep input.)
> - **Update later on 2026-12-21:** Member 3's `vit.py` and Member
>   4's `efficient_cnn.py` are delivered (both builders return raw
>   logits, random initialisation, no pretrained weights; the runner
>   accepts `build_vit_classifier` / `build_efficient_cnn`). Member 3's
>   7 ViT trials are **verified** from his Drive folder (read-only):
>   all protocol-compliant (seed 42, batch 128, flip + 0.1 translation
>   augmentation, max 4,500 steps, VAL early stopping patience 5 on
>   val_loss, 11,031 train / 1,225 val). Best is `vit_t04_patch4`,
>   VAL macro-F1 0.6365403667, accuracy 0.6367346939, 835,722 params,
>   best_step 2340, early_stopped. The records are **not yet in
>   `results/runs/`** - Member 3 still needs to push/import the 21
>   files (7 json + 7 jsonl + 7 config yaml) from Drive `vit_runs/`,
>   so Table 2.1 still shows ViT as pending locally until then.
>   Member 4's efficient-CNN trial records are still missing.
>   Standing so far: ResNet 0.7751 > ViT 0.6365; best classifier NOT
>   DECIDED until the efficient-CNN trials land.
>
>   Verified ViT trials (VAL macro-F1):
>
>   | Trial | Change | VAL macro-F1 |
>   |---|---|---|
>   | `vit_t01` | default | 0.5988 |
>   | `vit_t02` | lr 3e-4 | 0.5673 |
>   | `vit_t03` | lr 1e-3 | 0.6060 |
>   | `vit_t04_patch4` | **patch_size 4 (best)** | **0.6365** |
>   | `vit_t05` | dropout 0.2 | 0.5844 |
>   | `vit_t06` | wider (embed_dim 192, num_heads 6) | 0.5791 |
>   | `vit_t07` | shallower (depth 4) | 0.6050 |
>
>   Exact winning t04 config (from `vit_t04_patch4_config.yaml`):
>   patch_size 4, embed_dim 128, depth 6, num_heads 4, mlp_ratio 2.0,
>   dropout_rate 0.1, attention_dropout_rate 0.0; trained with AdamW
>   lr 0.0005, weight_decay 0.05, cosine alpha 0.01. The architecture
>   settings are now in `configs/optimizers/sweep.yaml` under
>   `classifiers.vit`.
> - **make_tables fix (2026-12-21):** `python -m src.tools.make_tables`
>   crashed on Member 1's `results/runs/ref_selection.json` (a
>   selection summary, not a run record). The table tool now skips
>   selection/test summaries (`ref_selection.json`, `ref_test.json`)
>   with a stderr warning, accepts the pretrained-reference trial
>   shape (`ref_t*`: `run` ID, no study/status) into the ledger, and
>   still raises on genuinely malformed records. Neither
>   `ref_selection.json` nor `run_reference.py` was touched.
> - **Approved/frozen 2026-12-21:** Youssef approved the
>   learning-rate grids/key settings (section 2) and the
>   predictions draft (section 5). The grids are frozen; the
>   approved predictions have been appended to the shared
>   `results/predictions.md` (Youssef, Member 5, 21 December 2026)
>   so they are ready to commit before any real runs, per
>   README 10.2. Still pending (not approved by this): the
>   best-classifier choice, the three-seed-mean / seed-42 TEST
>   representative rule, and copying/committing these files.
>
> The run IDs below use the locked classifier
> (`opt_efficient_cnn_...`). Historical status bullets below are
> kept as the dated record; the lock announcement above supersedes
> their "not decided / records missing" statements.

## 1. What the study is, in one paragraph

Take the best of the three advanced classifiers (ResNet-type, efficient
CNN, ViT), chosen by VAL macro-F1. Retrain that same classifier from
random initialisation with five optimisers - SGD (Nesterov), RMSprop,
Adam, AdamW and NAdam - changing only the optimiser. Everything else is
frozen and identical to the classifier trials: same TRAIN/VAL split,
same augmentation (horizontal flip + 10% translation), batch size 128,
4,500-step ceiling, validation every 90 steps, VAL-loss early stopping
with patience 5, cosine learning-rate schedule, seed 42. The swept
learning rate is the *initial* rate of that cosine schedule.

The sweep has three stages:

| Stage | What | Runs |
|---|---|---|
| 1 | Five learning rates per optimiser (log scale) | 25 |
| 2 | Two other values of one key setting per optimiser, at its best stage-1 learning rate | 10 |
| 3 | Two more seeds (123, 456) for each optimiser's best setting | 10 |
| Total | 35 runs for the comparison (README 8.2) + 10 extra-seed runs = 45 records | 45 |

Stage 2 and stage 3 run lists are generated by the runner from the real
run records of the previous stage; they are never typed by hand. If a
previous stage is incomplete, the runner refuses and lists the missing
run IDs. A failed/diverged run still counts as a recorded result (it
just cannot win a selection), which is the honest outcome for a
learning rate that is too high.

## 2. Learning-rate grids and key settings (APPROVED/FROZEN 2026-12-21)

Five rates per optimiser, half a decade apart (each step multiplies by
about 3.16), so the grid covers "too slow", "good" and "unstable" in
only five runs:

| Optimiser | Learning rates | Key setting (default -> alternatives) | Why |
|---|---|---|---|
| SGD (Nesterov) | 1e-3, 3e-3, 1e-2, 3e-2, 1e-1 | momentum 0.9 -> 0.8, 0.95 | SGD has no per-parameter step adaptation, so it needs a higher grid. 1e-2 is the usual centre for a batch-normalised ResNet at batch 128. Momentum is SGD's defining extra knob. |
| RMSprop | 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 | momentum 0.0 -> 0.5, 0.9 | Grid centred on the Keras default 1e-3. Adding momentum tests whether RMSprop needs the same "memory of direction" SGD has. |
| Adam | 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 | beta_2 0.999 -> 0.9, 0.99 | 1e-3 already worked for this ResNet in Milestone 1. beta_2 controls how long Adam remembers squared gradients; smaller values forget faster. |
| AdamW | 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 | weight_decay 1e-4 -> 0, 1e-2 | Same grid as Adam so the two are directly comparable. Weight decay is the whole point of AdamW, so test none vs strong. |
| NAdam | 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 | beta_2 0.999 -> 0.9, 0.99 | Same grid and key setting as Adam, isolating the Nesterov-style look-ahead as the only difference. |

These grids are a judgement call, not something the brief fixes.
**Youssef approved/froze these grids and key settings on
2026-12-21.** They are in `configs/optimizers/sweep.yaml`. Do not
change them after stage 1 starts; any change before then needs a new
explicit approval recorded here and in the config header.

## 3. Stage-1 run list (locked classifier: efficient_cnn)

Print the live list any time with
`python -m src.experiments.run_optimizers list --stage 1`
(add `--format json` to hand the list out as data).

| Run ID | Optimiser | Initial LR | Key setting | Seed |
|---|---|---|---|---|
| `opt_efficient_cnn_sgd_lr1e-3_s42` | SGD (Nesterov) | 0.001 | momentum=0.9 | 42 |
| `opt_efficient_cnn_sgd_lr3e-3_s42` | SGD (Nesterov) | 0.003 | momentum=0.9 | 42 |
| `opt_efficient_cnn_sgd_lr1e-2_s42` | SGD (Nesterov) | 0.01 | momentum=0.9 | 42 |
| `opt_efficient_cnn_sgd_lr3e-2_s42` | SGD (Nesterov) | 0.03 | momentum=0.9 | 42 |
| `opt_efficient_cnn_sgd_lr1e-1_s42` | SGD (Nesterov) | 0.1 | momentum=0.9 | 42 |
| `opt_efficient_cnn_rmsprop_lr1e-4_s42` | RMSprop | 0.0001 | momentum=0.0 | 42 |
| `opt_efficient_cnn_rmsprop_lr3e-4_s42` | RMSprop | 0.0003 | momentum=0.0 | 42 |
| `opt_efficient_cnn_rmsprop_lr1e-3_s42` | RMSprop | 0.001 | momentum=0.0 | 42 |
| `opt_efficient_cnn_rmsprop_lr3e-3_s42` | RMSprop | 0.003 | momentum=0.0 | 42 |
| `opt_efficient_cnn_rmsprop_lr1e-2_s42` | RMSprop | 0.01 | momentum=0.0 | 42 |
| `opt_efficient_cnn_adam_lr1e-4_s42` | Adam | 0.0001 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_adam_lr3e-4_s42` | Adam | 0.0003 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_adam_lr1e-3_s42` | Adam | 0.001 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_adam_lr3e-3_s42` | Adam | 0.003 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_adam_lr1e-2_s42` | Adam | 0.01 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_adamw_lr1e-4_s42` | AdamW | 0.0001 | weight_decay=0.0001 | 42 |
| `opt_efficient_cnn_adamw_lr3e-4_s42` | AdamW | 0.0003 | weight_decay=0.0001 | 42 |
| `opt_efficient_cnn_adamw_lr1e-3_s42` | AdamW | 0.001 | weight_decay=0.0001 | 42 |
| `opt_efficient_cnn_adamw_lr3e-3_s42` | AdamW | 0.003 | weight_decay=0.0001 | 42 |
| `opt_efficient_cnn_adamw_lr1e-2_s42` | AdamW | 0.01 | weight_decay=0.0001 | 42 |
| `opt_efficient_cnn_nadam_lr1e-4_s42` | NAdam | 0.0001 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_nadam_lr3e-4_s42` | NAdam | 0.0003 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_nadam_lr1e-3_s42` | NAdam | 0.001 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_nadam_lr3e-3_s42` | NAdam | 0.003 | beta_2=0.999 | 42 |
| `opt_efficient_cnn_nadam_lr1e-2_s42` | NAdam | 0.01 | beta_2=0.999 | 42 |

How stage 2 is generated: for each optimiser, take the stage-1 run
with the highest VAL macro-F1; its learning rate is frozen, and the two
alternative key-setting values are run at that rate. Example shape
(not a result): if Adam's best stage-1 rate were 1e-3, stage 2 would
contain `opt_efficient_cnn_adam_lr1e-3_beta_2-0p9_s42` and
`opt_efficient_cnn_adam_lr1e-3_beta_2-0p99_s42`.

How stage 3 is generated: for each optimiser, take the best of its
seven settings (5 stage-1 + 2 stage-2) by VAL macro-F1 and rerun that
exact setting with seeds 123 and 456. That gives three seeds for each
optimiser's best setting, so the final comparison uses mean +/- SD
instead of one possibly lucky seed.

Final selection (PROPOSED, confirmation still pending before
stage 3): the winning optimiser/setting is the one with the
highest three-seed mean VAL macro-F1. Its original seed-42 run is the
representative that gets the single TEST evaluation, so the luckiest
seed is never the one sent to TEST. Youssef/team must confirm this
rule before stage 3 runs.

## 4. Commands

All commands run from the repository root. On Colab, mount Drive first
and point `--runs-dir` / `--checkpoint-root` at persistent Drive
folders, exactly as for the Milestone 1 ResNet trials, so a session
restart loses nothing. Copy the JSON/JSONL/effective-YAML files into
`results/runs/` afterwards; weights stay on Drive.

Dataset and splits (confirmed 2026-12-21): Member 1's Drive folder
"CI images"
(https://drive.google.com/drive/folders/1dEdKaw2EmtKL5LI5XAMzP69JPLjjSx5l)
contains exactly these files:

- `subset_64.npz` (127.6 MB) - the dataset array
- `train_indices.csv`, `val_indices.csv`, `test_indices.csv` - splits
- `labelled10pct_indices.csv` - the fixed 10%-label subset
- `rejected.csv` - rejected/converted-file record

In Colab: add that shared folder to your Drive (or download the files
and upload them to your own Drive), mount Drive, then copy
`subset_64.npz` into the session as README 10.5 describes and point
the runner at the copies, for example:

```python
from google.colab import drive
drive.mount("/content/drive")
# Adjust the source folder to where "CI images" landed in your Drive.
!cp "/content/drive/MyDrive/CI images/subset_64.npz" /content/subset_64.npz
!cp "/content/drive/MyDrive/CI images/train_indices.csv" /content/
!cp "/content/drive/MyDrive/CI images/val_indices.csv" /content/
!cp "/content/drive/MyDrive/CI images/test_indices.csv" /content/
!ls -lh /content/subset_64.npz /content/*_indices.csv
```

Then pass `--npz-path /content/subset_64.npz --splits-dir /content`
(the runner reads `train_indices.csv` / `val_indices.csv` /
`test_indices.csv` from the splits folder). Verify the file list
before running: `fid_real_stats_train.npz` is a different file (FID
statistics) and must not be passed as `--npz-path`.

```bash
# 0. See where the best-classifier decision stands (no data/GPU needed).
#    Expected now: efficient_cnn locked (effnet_t08_lr3e-3_nose,
#    0.7817 > ResNet 0.7751 > ViT 0.6365).
python -m src.experiments.run_optimizers select-best-classifier

# 0b. Table 2.1 from real run records. Dry-run prints it and writes
#     nothing; without --dry-run it writes
#     results/tables/table_2_1_classifiers.csv/.md from the real
#     records (all three advanced classifiers complete).
python -m src.experiments.run_optimizers collect-table-2-1 --dry-run
python -m src.experiments.run_optimizers collect-table-2-1

# 1. Print the run list to hand out (week 13 Monday duty)
python -m src.experiments.run_optimizers list --stage 1
python -m src.experiments.run_optimizers list --stage all

# 2. Dry-run: prints the plan, writes nothing, needs no data
python -m src.experiments.run_optimizers run --stage 1 --dry-run

# 3. Smoke run: 10 real steps, separate _smoke record, proves the
#    data + model + optimiser path before spending GPU hours
python -m src.experiments.run_optimizers run \
  --run-id opt_efficient_cnn_adamw_lr1e-3_s42 --smoke \
  --npz-path /content/subset_64.npz --splits-dir /content \
  --runs-dir "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/runs" \
  --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/checkpoints"

# 4. Stage 1 for real (rerun the same command with --resume after a
#    Colab disconnect; finished runs are skipped automatically)
python -m src.experiments.run_optimizers run --stage 1 --resume \
  --npz-path /content/subset_64.npz --splits-dir /content \
  --runs-dir "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/runs" \
  --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/checkpoints"

# Sharing the sweep across members' Colab accounts (README 10.5):
# each person takes one optimiser and records who ran it.
python -m src.experiments.run_optimizers run --stage 1 --optimizer sgd \
  --member "Member 3" --resume --npz-path ... --splits-dir ... \
  --runs-dir ... --checkpoint-root ...

# 5. Stages 2 and 3 (generated from the previous stage's records;
#    collect everyone's records into one runs folder first)
python -m src.experiments.run_optimizers list --stage 2 --runs-dir <runs>
python -m src.experiments.run_optimizers run --stage 2 --resume ...
python -m src.experiments.run_optimizers list --stage 3 --runs-dir <runs>
python -m src.experiments.run_optimizers run --stage 3 --resume ...

# 6. Table 2.2 (CSV + Markdown) and the LR-curve figure, from records
python -m src.experiments.run_optimizers collect --runs-dir results/runs

# 7. ONLY at the very end, once the team has frozen the best result:
#    the single TEST evaluation. Refused without the confirmation flag,
#    refused if the sweep is incomplete, and never overwrites an
#    existing final evaluation.
python -m src.experiments.run_optimizers eval-test --confirm-test-once \
  --npz-path ... --splits-dir ... --runs-dir ... --checkpoint-root ...
```

Time budget, honestly estimated from the Milestone 1 ResNet record
(about 11 minutes for an early-stopped run, 4,500-step ceiling): plan
roughly 10-25 minutes per run on a T4 depending on the winning
classifier, so 45 runs is several GPU-hours in total. Split stage 1
across members (one optimiser each) as the timeline already assumes
("everyone's sweep runs"), and keep checkpoints on Drive.

## 4b. Colab runbook - exact cells for the stage-1 sweep

Run these cells in order in a GPU Colab runtime. Stage 1 = 25 runs
on the locked efficient CNN. Nothing here touches TEST.

Cell 1 - mount Drive, copy data/splits, make persistent output dirs:

```python
from google.colab import drive
drive.mount("/content/drive")
# "CI images" must be added to your Drive first (shared folder from
# Member 1); adjust the path if it landed under a different name.
!cp "/content/drive/MyDrive/CI images/subset_64.npz" /content/subset_64.npz
!cp "/content/drive/MyDrive/CI images/train_indices.csv" /content/
!cp "/content/drive/MyDrive/CI images/val_indices.csv" /content/
!cp "/content/drive/MyDrive/CI images/test_indices.csv" /content/
!mkdir -p "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/runs"
!mkdir -p "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/checkpoints"
!ls -lh /content/subset_64.npz /content/*_indices.csv
```

Cell 2 - get the repo (private: sign in to GitHub when prompted;
never paste a token into a shared notebook), install the two small
deps Colab may lack (TensorFlow is preinstalled), verify GPU:

```bash
!git clone -b Milestone2 https://github.com/lucky517cloud/Computational-Intelligence-Project-Team-11.git
%cd Computational-Intelligence-Project-Team-11
!git log --oneline -3
!pip -q install pyyaml matplotlib
!python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

(If the clone already exists from an earlier session, use
`%cd Computational-Intelligence-Project-Team-11` then
`!git pull` instead, and check the log shows the lock commit.)

Cell 3 - verify the lock and the run list before spending GPU time:

```bash
!python -m src.experiments.run_optimizers select-best-classifier
!python -m src.experiments.run_optimizers list --stage 1
!python -m src.experiments.run_optimizers run --stage 1 --dry-run
```

Expected: best classifier `efficient_cnn`
(`effnet_t08_lr3e-3_nose`, 0.7817), 25 stage-1 runs with
`opt_efficient_cnn_...` IDs.

Cell 4 - smoke run first (10 real steps, separate `_smoke` record;
proves data + efficient CNN builder + optimiser path end to end):

```bash
!python -m src.experiments.run_optimizers run \
  --run-id opt_efficient_cnn_adamw_lr3e-3_s42 --smoke \
  --member "Member 5" \
  --npz-path /content/subset_64.npz --splits-dir /content \
  --runs-dir "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/runs" \
  --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/checkpoints"
```

Only continue if the smoke run finishes and writes its record to
the Drive runs folder.

Cell 5 - stage 1 for real. Either one person runs all 25, or split
by optimiser (one optimiser per member, 5 runs each; record who ran
what with `--member`). Full stage:

```bash
!python -m src.experiments.run_optimizers run --stage 1 --resume \
  --member "Member 5" \
  --npz-path /content/subset_64.npz --splits-dir /content \
  --runs-dir "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/runs" \
  --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/checkpoints"
```

One optimiser's share (example SGD; repeat with rmsprop / adam /
adamw / nadam and the runner's name):

```bash
!python -m src.experiments.run_optimizers run --stage 1 --optimizer sgd --resume \
  --member "Member 5" \
  --npz-path /content/subset_64.npz --splits-dir /content \
  --runs-dir "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/runs" \
  --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/M5_optimizers/checkpoints"
```

Resume behaviour: records and checkpoints live on Drive, so after a
Colab disconnect rerun cells 1-2, then the exact same cell-5
command with `--resume`; finished runs are skipped automatically
and an interrupted run resumes from its checkpoint. Do not delete
Drive records to "restart" a run - a failed/diverged run is a
recorded result.

`--resume` is also safe on the very first run: it means "skip
finished, resume interrupted, start fresh otherwise". (Bug fixed
2026-12-21 after the first Colab stage-1 attempt: fresh runs with
`--resume` used to fail with "resume=True but no latest checkpoint
exists" because the flag was passed straight to the Trainer; the
runner now only asks the Trainer to resume when a latest checkpoint
actually exists for that run. The smoke run
`opt_efficient_cnn_adamw_lr3e-3_s42_smoke` completed on Colab
before this fix; no stage-1 records were written by the failed
attempt, so rerunning the same `--resume` command starts clean.)

After stage 1: copy the 25 JSON/JSONL/effective-YAML records from
the Drive runs folder into the repo `results/runs/` (weights stay
on Drive), commit/push, then generate stage 2 from those records
(section 4, step 5). Member 5 collects everyone's records into one
`results/runs/` before stage 2, and likewise before stage 3.
Who runs which optimiser is a team decision still to make;
Member 5 hands out the list (`list --stage 1`) and collects.


## 5. Predictions - APPROVED 2026-12-21 and appended to predictions.md

Youssef approved the predictions draft below on 2026-12-21. It has
been appended (append-only; existing predictions unchanged) to the
shared `results/predictions.md` as Youssef (Member 5),
21 December 2026, for both the three-advanced-classifiers study and
the optimiser study, so it is ready to commit before any real runs
(README 10.2: predictions are committed before each main study, with
the owner's name). The text below is kept as the approved record.

---

# Predictions: M2 advanced classifiers

**Name:** Youssef (Member 5)
**Date:** 21 December 2026
**Baseline:** the Milestone 1 ResNet-type classifier (VAL macro-F1
0.7751 at learning rate 1e-3, AdamW), which per the 2026-12-21 team
decision is also the ResNet entry for Table 2.1. Written before the
Member 3 ViT and Member 4 efficient-CNN trials are available; the
ResNet number itself is already known, so this prediction is about
where the other two classifiers land relative to it.

| Comparison | What I expect | Why |
|---|---|---|
| ResNet vs efficient CNN vs ViT (VAL macro-F1) | ResNet and efficient CNN close at the top; ViT last. | We have only about 11k training images at 64x64. Convolutional models have locality built in, which helps with little data. A ViT must learn that structure from the data, so it usually needs much more of it. |
| Best advanced classifier vs the reused M1 ResNet entry | Within a few macro-F1 points of 0.7751. | Same data, same augmentation, same step budget; architecture changes alone rarely move this task by a lot. |

# Predictions: M2 optimiser study

**Name:** Youssef (Member 5)
**Date:** 21 December 2026
**Baseline:** the best advanced classifier retrained with AdamW at
learning rate 1e-3, weight decay 1e-4, cosine schedule, seed 42.
Written before launching any optimiser run.

| Comparison | What I expect | Why |
|---|---|---|
| Adam / AdamW / NAdam at their best LR | Very close to each other, probably the top group. | They share the same adaptive step-size idea; the differences (weight decay handling, Nesterov look-ahead) are second-order on a task this size. |
| SGD (Nesterov) at its best LR | Competitive, maybe slightly behind the Adam family within 4,500 steps. | SGD often generalises well but needs its learning rate and momentum tuned and more steps to settle; our step budget is fixed and short. Its best rate will be much higher (around 1e-2) than the Adam family's (around 1e-3). |
| RMSprop at its best LR | Behind Adam, ahead of a badly tuned SGD. | RMSprop adapts step sizes but has no momentum by default, so its path is noisier. |
| Learning-rate curves | An upside-down U for every optimiser: too low underfits in the step budget, too high is unstable or diverges. | This is the standard shape; the sweep is designed to show both ends. |
| Key settings | Small effects compared with the learning rate. | Momentum/beta_2/weight-decay changes refine a good learning rate; they do not rescue a bad one. |
| Three-seed spread | Seed-to-seed differences of the same order as the gaps between the top optimisers. | With 1,225 VAL images, small macro-F1 gaps may not be real; that is why the best setting gets three seeds. |

All runs use TRAIN and VAL only; TEST is evaluated once on the final
selected result.

---

## 6. Missing inputs - exact ask list (updated 2026-12-21, after lock)

Member 5 must not write other members' files, so these are asks, not
TODOs for Member 5:

- **Members 3/4 - resolved:** `vit.py` + 7 ViT trials and
  `efficient_cnn.py` + 8 efficient-CNN trials are in
  `results/runs/` on `Milestone2`; best classifier locked to
  efficient_cnn (status block above). Remaining team asks: agree
  who runs which optimiser in stage 1 (section 4b), and everyone
  returns their sweep records to Member 5 for collection.
- **Reply to Member 4 (Step 5 augmentation ask), ready to send:**
  "Locked 2026-12-21 by VAL macro-F1: efficient CNN wins -
  `effnet_t08_lr3e-3_nose` 0.7817 (width_mult 1.0, dropout 0.2,
  drop_connect 0.1, se_ratio 0.0, hidden_units 0; AdamW lr 3e-3,
  wd 1e-4). ResNet winner `resnet_t02_lr1e-3` 0.7751 (AdamW lr
  1e-3, wd 1e-4, base_filters 32, blocks [2,2,2,2]). ViT winner
  `vit_t04_patch4` 0.6365 (patch_size 4, embed_dim 128, depth 6,
  heads 4, mlp_ratio 2.0, dropout 0.1; AdamW lr 5e-4, wd 0.05).
  All seed 42, batch 128, flip + 0.1 translation, max 4,500
  steps, VAL early stopping. Note the efficient CNN margin over
  ResNet is small (0.0066, single seed)."
- **ResNet / Table 2.1 - resolved:** team decision (2026-12-21) is
  that the Milestone 1 ResNet trials count for Table 2.1, so Member 5
  does not need fresh M2 ResNet trial records. The selector and
  Table 2.1 generator already use `resnet_t01/t02/t03` (best
  `resnet_t02_lr1e-3`, VAL macro-F1 0.7751) as the ResNet entry.
- **Member 1 (data) - resolved:** the "CI images" Drive folder
  (https://drive.google.com/drive/folders/1dEdKaw2EmtKL5LI5XAMzP69JPLjjSx5l)
  contains `subset_64.npz`, `train_indices.csv`, `val_indices.csv`,
  `test_indices.csv`, `labelled10pct_indices.csv` and `rejected.csv`.
  No further ask; each runner just needs read access to that folder.
  The separate `fid_real_stats_train.npz` link is FID statistics,
  not sweep input.
- **Member 1 (custom AdamW):** `src/training/adamw_custom.py` is
  Member 1's work (README section 6) but sits inside Member 5's
  `src/training/` folder, and `tests/test_adamw.py` already checks it
  against the library version. The optimiser study itself uses the
  library AdamW through `src/training/optimizers.py`; Member 5 has
  not edited the custom implementation. Ownership/location ambiguity
  to confirm with the team, nothing blocking.
- **Youssef (next steps):** (1) send Member 5's working copy an
  updated repo ZIP so Table 2.1 files can be generated from the
  real effnet/vit records now in `results/runs/`; (2) copy/commit/
  push this lock package to `Milestone2`; (3) run the Colab smoke
  then stage 1 (section 4b), or hand out optimiser shares;
  (4) confirm the three-seed-mean / seed-42 TEST representative
  rule before stage 3. Grids/predictions approved/frozen
  2026-12-21.
- **Everyone:** stage-1 sweep records from whoever runs each
  optimiser, collected into one `results/runs/` folder before stage 2
  can be generated (week 13 Friday collection duty).

## 7. A-to-Z explanation for the oral (plain language)

**What is an optimiser?** Training means repeatedly nudging millions
of weights a little bit in the direction that reduces the loss. The
optimiser is the rule that decides how big each nudge is and in
exactly which direction. Same model, same data, different optimiser
rule can give a noticeably different final score - that is what this
study measures.

**What does each one do differently?**

- **SGD (Nesterov):** the simplest rule. Step downhill, but keep some
  momentum like a rolling ball, and look slightly ahead before
  stepping (that is the Nesterov part). One learning rate for every
  weight, so the rate has to be chosen carefully and is usually
  larger than Adam's.
- **RMSprop:** gives each weight its own step size. Weights whose
  gradients are usually large get smaller steps; weights with small
  gradients get bigger steps. No momentum by default.
- **Adam:** RMSprop's per-weight step sizes plus momentum (it tracks
  both the average gradient and the average squared gradient).
  beta_1 and beta_2 control how fast those averages forget the past.
- **AdamW:** Adam, plus weight decay done properly: weights are
  shrunk a little every step, separately from the gradient. That
  regularises the model. In plain Adam, adding decay through the
  loss interacts with the adaptive step sizes and works worse.
- **NAdam:** Adam with the Nesterov look-ahead idea applied to its
  momentum term.

**Why five learning rates on a log scale?** The learning rate is the
single most important setting, and its good values are spread over
orders of magnitude (0.0001 to 0.1), not evenly spaced numbers. Half-
decade steps cover two decades in five runs and should show the
upside-down-U shape: too small learns too slowly for our fixed
4,500-step budget, too large jumps around or diverges.

**Why is SGD's grid higher?** Because SGD does not adapt step sizes
per weight, it needs a bigger base rate to make progress in the same
number of steps. Using Adam's grid for SGD would not be "fair", it
would just handicap SGD; fairness here means same data, budget and
rules, with each optimiser given a sensible range to search.

**Why a key setting after the learning rate?** The brief asks for it,
and it tests the one extra knob that defines each optimiser
(momentum for SGD/RMSprop, beta_2 for Adam/NAdam, weight decay for
AdamW) at the already-good learning rate, instead of searching
everything at once, which would explode the number of runs.

**Why select on VAL and touch TEST once?** VAL is our practice exam:
we may look at it as often as we like to make choices. TEST is the
real exam. If we chose settings by TEST score, we would be fitting
to the exam questions and the score would flatter us. So every
choice - best classifier, best learning rate, best setting, best
optimiser - is made on VAL macro-F1, and TEST is opened once at the
end to report the final number honestly.

**Why three seeds for the best setting?** One run can be lucky: the
random initialisation and batch order change the score. Three seeds
give a mean and a spread, so a 0.005 macro-F1 gap between optimisers
is not mistaken for a real difference when the seed spread is bigger.

**Why is everything else frozen?** If augmentation, step budget or
early stopping changed between optimisers, we could not tell whether
a score difference came from the optimiser or from the changed
rules. One variable at a time is what makes the comparison mean
anything.

**What if a run diverges?** Its record stays, marked failed. That is
a real result about that learning rate, not something to hide or
quietly rerun until it looks good.

**Where do the numbers in Table 2.2 come from?** Only from the JSON
run records, generated by the `collect` command. Nobody types results
into the table by hand, so the table can always be regenerated and
checked against the records.

**Why does Table 2.1 reuse the Milestone 1 ResNet trials?** The team
decided on 2026-12-21 that the M1 ResNet trials count as the ResNet
entry for Table 2.1: same data, augmentation, step budget and
early-stopping rule, so rerunning them would spend GPU hours to
measure the same thing. The reused entry is labelled as such in the
table (`resnet_t02_lr1e-3`, VAL macro-F1 0.7751). The ViT trials are
verified (best `vit_t04_patch4`, VAL macro-F1 0.6365) but its row
fills in only once Member 3 imports the records into
`results/runs/`; the efficient CNN row stays pending until Member 4
delivers his trials. The best-classifier decision is only made once
all three entries exist.
