| Model | From | Run | Params | Train min | Peak GPU MB | ms / image | Kind | Hardware |
|---|---|---|---|---|---|---|---|---|
| Convolutional VAE (chosen) | M1 | vae_z256 | 3926915 | 2.3 | 1678.2 | 0.0620 | generation | Tesla T4 |
| Linear probe (frozen VAE encoder) | M1 | probe_linear_t7 | 2570 | 0.3 | 28.7 | 0.1649 | inference | Tesla T4 |
| MLP probe (frozen VAE encoder) | M1 | probe_mlp_t5 | 136714 | 0.2 | 26.0 | 0.2368 | inference | Tesla T4 |
| Fine-tuned VAE encoder | M1 | finetune_t03_lr1e-3 | 1439818 | 3.9 | 1700.2 | 0.0838 | inference | Tesla T4 |
| Supervised baseline | M1 | supervised_t07_h512 | 1573962 | 4.3 | 1697.5 | 0.1214 | inference | Tesla T4 |
| Pretrained reference (ResNet, ImageNet weights) | M1 | ref_t5 | 23608202 | 8.0 | 6254.2 | 1.2583 | inference | Tesla T4 |
| Residual CNN (ResNet-type, from scratch) | M2 | resnet_t02_lr1e-3 | 2802410 | 11.3 | 2017.1 | 0.5234 | inference | Tesla T4 |
| Efficient CNN (from scratch) | M2 | effnet_t08_lr3e-3_nose | 476362 | 10.1 | 1669.0 | 0.5969 | inference | Tesla T4 |
| Vision Transformer (ViT, from scratch) | M2 | vit_t04_patch4 | 835722 | 20.0 | 3735.2 | 1.2887 | inference | Tesla T4 |
| Best classifier of the optimiser study | M2 | opt_efficient_cnn_rmsprop_lr1e-2_s42 | 476362 | 7.6 | 1363.9 |  |  | GPU (name not recorded) |
| VAE-GAN (generator + discriminator) | M2 | vaegan_adv10_dlr1e4 | 6691652 | 21.9 | 5585.3 | 0.0665 | generation | Tesla T4 |
| Linear probe (frozen VAE-GAN encoder) | M2 | probe_linear_vaegan | 2570 | 0.3 | 134.0 | 0.3253 | inference | Tesla T4 |
