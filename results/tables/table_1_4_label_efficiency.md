<<<<<<< HEAD
| model | label_fraction | seed | val_accuracy | val_macro_f1 | test_accuracy | test_macro_f1 | training_seconds | parameters |
|---|---|---|---|---|---|---|---|---|
| Supervised | 10% | 42 | 0.4367 | 0.4312 |  |  | 43.4 | 1573962 |
| Supervised | 10% | 123 | 0.3649 | 0.3457 |  |  | 37.3 | 1573962 |
| Supervised | 10% | 456 | 0.3739 | 0.3716 |  |  | 38.8 | 1573962 |
| Supervised mean +/- SD | 10% | n=3 | 0.3918 +/- 0.0391 | 0.3828 +/- 0.0438 |  |  |  |  |
| Supervised | 100% | selected | 0.6808 | 0.6862 |  |  | 258.5 | 1573962 |
| Fine-tuned | 10% | 42 | 0.4065 | 0.4106 |  |  | 37.8 | 1439818 |
| Fine-tuned | 10% | 123 | 0.3984 | 0.3884 |  |  | 36.2 | 1439818 |
| Fine-tuned | 10% | 456 | 0.4278 | 0.4241 |  |  | 36.1 | 1439818 |
| Fine-tuned mean +/- SD | 10% | n=3 | 0.4109 +/- 0.0152 | 0.4077 +/- 0.0180 |  |  |  |  |
| Fine-tuned | 100% | selected | 0.6596 | 0.6665 |  |  | 236.6 | 1439818 |
=======
| Model | 100 % run | 100 % VAL F1 | 100 % TEST F1 | Seeds | 10 % VAL F1 | 10 % TEST acc | 10 % TEST F1 |
|---|---|---|---|---|---|---|---|
| Linear probe (frozen VAE encoder) | probe_linear_t7 | 0.4035 | 0.3809 | 3 | 0.2817 ± 0.0099 | 0.2753 ± 0.0012 | 0.2688 ± 0.0042 |
| MLP probe (frozen VAE encoder) | probe_mlp_t5 | 0.4463 | 0.4368 | 3 | 0.3016 ± 0.0030 | 0.3040 ± 0.0140 | 0.3041 ± 0.0135 |
| Fine-tuned encoder | finetune_t03_lr1e-3 | 0.6665 | 0.6207 | 3 | 0.4077 ± 0.0181 | 0.3960 ± 0.0416 | 0.3904 ± 0.0452 |
| Supervised baseline | supervised_t07_h512 | 0.6862 | 0.6436 | 3 | 0.3829 ± 0.0438 | 0.3880 ± 0.0401 | 0.3724 ± 0.0407 |
>>>>>>> d802f59c9ffe1ea12ab69962f1b590d43f5af27a
