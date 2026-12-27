| generator | sampling | n_generated | fid | kid_mean | kid_std | classifier_agreement_pct | classifier | recon_mse_val_01_det | recon_mse_val_01_sampled | training_time_s | generation_ms_per_image |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VAE (Milestone 1, vae_z256) | prior N(0,I) | 10000 | 217.17 | 0.1955 | 0.0022 |  |  | 0.01168 | 0.01309 | 138.2 | 1.879 |
| VAE (Milestone 1, vae_z256) | class-conditional (per-class Gaussian on latent means) | 10000 | 192.59 | 0.1343 | 0.0019 | 25.6 | effnet_t08_lr3e-3_nose | 0.01168 | 0.01309 | 138.2 | 1.879 |
| VAE-GAN (vaegan_adv10_dlr1e4) | prior N(0,I) | 10000 | 201.04 | 0.1602 | 0.0017 |  |  | 0.0114 | 0.01263 | 974.6 | 1.896 |
| VAE-GAN (vaegan_adv10_dlr1e4) | class-conditional (per-class Gaussian on latent means) | 10000 | 195.83 | 0.1331 | 0.0019 | 25.6 | effnet_t08_lr3e-3_nose | 0.0114 | 0.01263 | 974.6 | 1.896 |
