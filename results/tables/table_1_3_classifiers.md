| Model | Selected run | VAL acc | VAL F1 | TEST acc | TEST F1 | Params | Train s | Infer s | Peak GPU MB |
|---|---|---|---|---|---|---|---|---|---|
<<<<<<< HEAD
| Linear probe (frozen VAE encoder) | probe_linear_t7 | 0.4041 | 0.4035 |  |  | 2570 | 20.4 | 0.202 | 28.7 |
| MLP probe (frozen VAE encoder) | probe_mlp_t5 | 0.4449 | 0.4463 |  |  | 136714 | 11.4 | 0.290 | 26.0 |
| Fine-tuned encoder | finetune_t03_lr1e-3 | 0.6596 | 0.6665 | 0.6200 | 0.6207 | 1439818 | 236.6 |  | 1700.2 |
| Supervised baseline | supervised_t07_h512 | 0.6808 | 0.6862 | 0.6440 | 0.6436 | 1573962 | 258.5 |  | 1697.5 |
=======
| Linear probe (frozen VAE encoder) | probe_linear_t7 | 0.4041 | 0.4035 | 0.3880 | 0.3809 | 2570 | 20.4 | 0.202 | 28.7 |
| MLP probe (frozen VAE encoder) | probe_mlp_t5 | 0.4449 | 0.4463 | 0.4380 | 0.4368 | 136714 | 11.4 | 0.290 | 26.0 |
| Fine-tuned encoder | finetune_t03_lr1e-3 | 0.6596 | 0.6665 | 0.6200 | 0.6207 | 1439818 | 236.6 | 0.103 | 1700.2 |
| Supervised baseline | supervised_t07_h512 | 0.6808 | 0.6862 | 0.6440 | 0.6436 | 1573962 | 258.5 | 0.149 | 1697.5 |
>>>>>>> d802f59c9ffe1ea12ab69962f1b590d43f5af27a
