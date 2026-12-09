# Member 5: Milestone 1 verification log

Generated: 2026-12-08 22:31 UTC

**Overall status: PENDING.**

## Run-record audit

- Existing M1 run records expected: 44; found: 44.
- Successful terminal statuses: 25 completed and 19 early-stopped; failed or unfinished among these: 0.
- Total run-record JSON files with a run ID in this folder: 44.
- Member 4's 10%-label seed runs: 6/6 finished.
- Seed configs, JSONL histories, and one-time TEST evaluation JSONs present for all six seeds: yes.
- Framework real-data smoke records found in this run-record folder: 0.

| Study | Expected | Found |
|---|---:|---:|
| VAE settings | 6 | 6 |
| Linear probes | 8 | 8 |
| MLP probes | 8 | 8 |
| Supervised classifier trials | 8 | 8 |
| Fine-tuning classifier trials | 8 | 8 |
| M4 10%-label runs | 6 | 6 |
| M5 ResNet trials | 3 | 0 |

## Six 10%-label runs

All six requested runs are already recorded. They use seeds 42, 123, and 456 for each of the supervised and fine-tuned models.

- Supervised: VAL accuracy 0.3918 +/- 0.0391; macro-F1 0.3829 +/- 0.0438 (mean +/- sample SD, n=3).
- Fine-tuned: VAL accuracy 0.4109 +/- 0.0152; macro-F1 0.4077 +/- 0.0181 (mean +/- sample SD, n=3).
- Interpretation under the project's seed-spread rule: the macro-F1 difference is not larger than the larger sample SD, so this six-run comparison does not establish a reliable winner at 10% labels.

## Outstanding items

- ResNet trials still need GPU runs and records: resnet_t01_lr3e-4, resnet_t02_lr1e-3, resnet_t03_lr3e-3.
- No framework real-data smoke run record is present in this checkout's run-record folder.
- No Table 1.3 CSV is present under results/tables/.
- No Table 1.4 CSV is present under results/tables/.

The six 10%-label seed runs were not repeated. Their recorded statuses are `early_stopped`, which is a normal terminal status under the configured validation-loss patience rule.
