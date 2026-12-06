Member 4 - Milestone 1: Encoder Classifiers and Label Efficiency

Project: Learning ImageNet Representations with VAEs and GANs (CSE473, Fall 2026, Team T42)
Author: Aya Mohamed Hasan (Member 4 - Fine-tuning and Augmentation)
Repository: https://github.com/lucky517cloud/Computational-Intelligence-Project-Team-11 (branch Milestone1)

1. Purpose

Test whether the frozen-then-fine-tuned vae_z256 encoder helps 10-class classification at 100% and 10% of the labels, compared with the same architecture trained from random initialisation.

Member 4 owns two of the five required classifiers (README 7.4):

Fine-tuned encoder (vae_z256 encoder weights + head, encoder unfrozen), 100% and 10% labels.
Supervised baseline (identical encoder + head, random init), 100% and 10% labels.

Linear/MLP probes and the pretrained reference are Member 3's work.

2. Data contract (ICD sections 3, 5, 11)
File: subset_64.npz on Drive, keys x (12756, 64, 64, 3) uint8 and y (12756,) int 0..9. SHA-256 of the array bytes: d895e638b716fa54610059aa4cfbefd847a96d04380f87d7de3dc8601db9ed5a.
Loaded through src/data/dataset.py::load_split(..., value_range="[-1,1]"), which returns float32 in [-1, 1].
Splits (index CSVs, columns index,file,label,split): TRAIN 11,031, VAL 1,225, TEST 500, labelled-10% subset of TRAIN (about 1,103).
TEST is blocked unless final_eval=True; src/data/classifier_data.py exposes this as allow_test.
Classes: 0 agama, 1 boa constrictor, 2 horned viper, 3 Chihuahua, 4 Japanese spaniel, 5 joystick, 6 monitor, 7 radio telescope, 8 stopwatch, 9 bubble.
3. Files and cross-member dependencies
File	Owner	Role
src/data/dataset.py, configs/dataset.yaml	Member 1	load_split, find_splits_dir, TEST blocking
src/data/transforms.py	Member 1	make_classifier_train_batch_transform (flip + 10% reflect translation), shared by all classifiers
src/models/vae/encoder.py	Member 2	build_encoder(latent_dim, filters, name) returns [z_mean, z_log_var]; weights vae_z256_encoder.weights.h5
src/training/trainer.py, checkpoint.py, run_record.py, optimizers.py, scheduler.py	Member 5	Step-budgeted loop, early stopping, checkpoints, run records, AdamW + cosine
src/models/classifiers/encoder_classifier.py	Member 4	Encoder (z_mean only) + optional hidden layer/dropout + Dense(10) logits
src/data/classifier_data.py	Member 4	tf.data pipelines, TEST protection
configs/classifiers/supervised.yaml, finetune.yaml	Member 4	Default (trial 1) settings
src/experiments/run_classifiers.py	Member 4	Training, resume, 10%-label reuse, one-time TEST evaluation
tests/test_encoder_classifier.py	Member 4	Shapes, freezing, weight loading, parameter count, TEST blocking, augmentation, metrics
results/predictions.md	Member 4	Predictions committed before any run

Design notes:

The z_log_var branch is removed from the classifier, so it is not trained and not counted (default model: 1,439,818 parameters).
Each run saves its effective config to <runs_dir>/<run_id>_config.yaml.
The best weights are exported to <checkpoint_root>/<run_id>/<run_id>_best.weights.h5; its SHA-256 is stored in the run record (experiment_metadata.best_weights_sha256). Checkpoints are tf.train checkpoints under latest/ and best/, plus this exported file.
--eval-test-once rebuilds the model from the saved config, loads that exact weights file and writes <run_id>_final_eval.json. It refuses a second run unless --force-eval is given.
4. Protocol (README 10.4 and 13)
Every classifier uses the same augmentation, early stopping on VAL loss (patience 5, validation every 90 steps) and the same max_steps=4500 (about 52 epochs at 100% labels).
At most 8 trials per model, all at 100% labels, one setting changed at a time from trial 1, every trial logged in results/runs/. The winner is the trial with the highest VAL macro-F1.
10% labels: reuse the winner unchanged (--from-run) on the fixed labelled subset with seeds 42, 123, 456; report mean and SD. A gap counts only if it exceeds the larger of the two SDs.
TEST is evaluated once per final model: 2 winners at 100% plus 6 runs at 10% (8 models).
5. Report deliverables (README 7.6)
Table 1.3: top-1 accuracy and macro-F1 on VAL and TEST, trainable/total parameters, training time.
Table 1.4: 10% labels (mean +/- SD over 3 seeds) next to 100% labels.
Fig. 5: 10x10 TEST confusion matrix of the best eligible classifier (highest VAL macro-F1), with a note on the most confused pair.
6. Runbook
6.1 Local check and push
powershell
git checkout Milestone1
git pull origin Milestone1
python -m pytest tests/test_encoder_classifier.py -v
git add results/predictions.md
git commit -m "Member 4: pre-register M1 classification predictions"
git add src/models/classifiers/encoder_classifier.py src/data/classifier_data.py src/experiments/run_classifiers.py configs/classifiers/supervised.yaml configs/classifiers/finetune.yaml tests/test_encoder_classifier.py docs/member4_m1_classifiers.md
git commit -m "Member 4: z_mean-only classifier, saved effective configs, weight export, safe TEST eval"
git push origin Milestone1
6.2 Colab setup (T4 GPU)
python
from google.colab import drive; drive.mount('/content/drive')
bash
cd /content
git clone https://<USER>:<TOKEN>@github.com/lucky517cloud/Computational-Intelligence-Project-Team-11.git repo
cd repo && git checkout Milestone1
pip -q install pandas pyyaml
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
cp "/content/drive/MyDrive/CI images/subset_64.npz" /content/subset_64.npz
ls results/splits data/splits 2>/dev/null
python -m pytest tests/test_encoder_classifier.py -q
6.3 Smoke test (does not touch TEST or real records)
bash
python -m src.experiments.run_classifiers --config configs/classifiers/finetune.yaml --run-id smoke --max-steps 20 \
  --npz-path /content/subset_64.npz --checkpoint-root /content/smoke_ck --runs-dir /content/smoke_runs

Expected: parameter count 1,439,818 and no "VAL loss differs" warning.

6.4 Weeks 9-10: trials (100% labels)
bash
NPZ=/content/subset_64.npz
CK="/content/drive/MyDrive/CI Project Checkpoints/checkpoints/m1_classifiers"
RUNS="/content/drive/MyDrive/CI Project Checkpoints/run_records"
run() { python -m src.experiments.run_classifiers --npz-path "$NPZ" --checkpoint-root "$CK" --runs-dir "$RUNS" "$@"; }
S=configs/classifiers/supervised.yaml; F=configs/classifiers/finetune.yaml

run --config $S --run-id supervised_t01_default
run --config $S --run-id supervised_t02_lr3e-4  --lr 0.0003
run --config $S --run-id supervised_t03_lr3e-3  --lr 0.003
run --config $S --run-id supervised_t04_wd1e-3  --weight-decay 0.001
run --config $S --run-id supervised_t05_do0     --dropout 0.0
run --config $S --run-id supervised_t06_do05    --dropout 0.5
run --config $S --run-id supervised_t07_h512    --head-hidden 512
run --config $S --run-id supervised_t08_wd1e-2  --weight-decay 0.01

run --config $F --run-id finetune_t01_default
run --config $F --run-id finetune_t02_lr1e-4    --lr 0.0001
run --config $F --run-id finetune_t03_lr1e-3    --lr 0.001
run --config $F --run-id finetune_t04_from_conv3 --unfreeze-from conv3
run --config $F --run-id finetune_t05_from_conv4 --unfreeze-from conv4
run --config $F --run-id finetune_t06_do05      --dropout 0.5
run --config $F --run-id finetune_t07_h512      --head-hidden 512
run --config $F --run-id finetune_t08_wd1e-3    --weight-decay 0.001

Interrupted run: run --run-id <id> --resume. Never reuse a run ID.

Select winners by VAL macro-F1 (metrics.best_val_detailed.macro_f1 in each run record).

6.5 Week 11: 10% labels, 3 seeds
bash
for s in 42 123 456; do
  run --from-run supervised_<winner> --run-id supervised_10pct_s$s --use-10pct --seed $s
  run --from-run finetune_<winner>   --run-id finetune_10pct_s$s   --use-10pct --seed $s
done
6.6 Week 11: TEST, once per final model (8 models)
bash
run --run-id supervised_<winner> --eval-test-once

Repeat for every final run ID. Add each weights path and SHA-256 to results/checkpoints.csv.

6.7 Save run records to git
bash
cp "$RUNS"/* results/runs/
git add results/runs && git commit -m "Member 4: M1 classifier runs" && git push origin Milestone1
7. Known notes
README and ICD still quote about 11,700 TRAIN and 1,300 VAL images; the real counts are 11,031 and 1,225 (see configs/dataset.yaml).
Python and TensorFlow versions are TBD in the ICD; record the Colab versions in the report.