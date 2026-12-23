| Model | From | Selected run | VAL acc | VAL F1 | TEST acc | TEST F1 | Params | Train s | Infer s | Peak GPU MB | Best of 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Linear probe (frozen VAE encoder) | M1 (reused) | probe_linear_t7 | 0.4041 | 0.4035 | 0.3880 | 0.3809 | 2570 | 20.4 | 0.202 | 28.7 | n/a |
| MLP probe (frozen VAE encoder) | M1 (reused) | probe_mlp_t5 | 0.4449 | 0.4463 | 0.4380 | 0.4368 | 136714 | 11.4 | 0.290 | 26.0 | n/a |
| Fine-tuned encoder | M1 (reused) | finetune_t03_lr1e-3 | 0.6596 | 0.6665 | 0.6200 | 0.6207 | 1439818 | 236.6 | 0.103 | 1700.2 | n/a |
| Supervised baseline | M1 (reused) | supervised_t07_h512 | 0.6808 | 0.6862 | 0.6440 | 0.6436 | 1573962 | 258.5 | 0.149 | 1697.5 | n/a |
| Pretrained reference (upper reference, TEST only) | M1 (reused) | ref_t5 | 0.9363 | 0.9375 | 0.9460 | 0.9458 | 23608202 | 477.2 | 1.541 | 6254.2 | n/a |
| Residual CNN (ResNet-type, from scratch) | M1 (reused) | resnet_t02_lr1e-3 | 0.7682 | 0.7751 |  |  | 2802410 | 676.7 | 0.641 | 2017.1 |  |
| Efficient CNN (from scratch) | M2 | effnet_t08_lr3e-3_nose | 0.7755 | 0.7817 | 0.7380 | 0.7391 | 476362 | 608.8 | 0.731 | 1669.0 | yes |
| Vision Transformer (ViT, from scratch) | M2 | vit_t04_patch4 | 0.6367 | 0.6365 | 0.6140 | 0.6134 | 835722 | 1201.4 | 1.579 | 3735.2 |  |
