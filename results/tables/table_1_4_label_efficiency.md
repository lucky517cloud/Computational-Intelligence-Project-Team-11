| Model | 100 % run | 100 % VAL F1 | 100 % TEST F1 | Seeds | 10 % VAL F1 | 10 % TEST acc | 10 % TEST F1 |
|---|---|---|---|---|---|---|---|
| Linear probe (frozen VAE encoder) | probe_linear_t7 | 0.4035 | 0.3809 | 3 | 0.2817 ± 0.0099 | 0.2753 ± 0.0012 | 0.2688 ± 0.0042 |
| MLP probe (frozen VAE encoder) | probe_mlp_t5 | 0.4463 | 0.4368 | 3 | 0.3016 ± 0.0030 | 0.3040 ± 0.0140 | 0.3041 ± 0.0135 |
| Fine-tuned encoder | finetune_t03_lr1e-3 | 0.6665 | 0.6207 | 3 | 0.4077 ± 0.0181 | 0.3960 ± 0.0416 | 0.3904 ± 0.0452 |
| Supervised baseline | supervised_t07_h512 | 0.6862 | 0.6436 | 3 | 0.3829 ± 0.0438 | 0.3880 ± 0.0401 | 0.3724 ± 0.0407 |
