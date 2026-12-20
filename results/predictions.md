# Predictions: VAE settings study

**Name:** Raed Hassan
**Date:** 27 November 2026
**Baseline:** `vae_default` (latent 128, beta = 1, KL warm-up on). Each prediction below is compared with this run. Written before launching the other five runs.

| Run | What changes | What I expect | Why |
|---|---|---|---|
| `vae_z64` | Latent size 64 | About the same as the default | The model only uses as many latent dimensions as it needs, so a smaller latent should not hurt much. |
| `vae_z256` | Latent size 256 | About the same as the default | The extra dimensions will mostly stay unused. |
| `vae_beta0.5` | beta = 0.5 | Better reconstruction, higher KL, more active units | A smaller beta makes the KL term cheaper, so the model stores more detail in the latent. |
| `vae_beta4` | beta = 4 | Worse (blurrier) reconstruction, much lower KL, fewer active units | A larger beta makes information in the latent expensive, so some dimensions may collapse to the prior. |
| `vae_nowarm` | KL warm-up off | About the same final results as the default | The reconstruction term is much larger than the KL term, so the model is unlikely to ignore the latent. |

**Note:** negative ELBO is always computed with beta = 1, so I expect the beta = 0.5 and beta = 4 runs to score worse on it than the default, even though they trained on a different objective.

---

# Predictions: M1 classification and label efficiency

**Name:** Aya Mohamed Hasan (Member 4)
**Date:** 7 December 2026
**Baselines:** supervised encoder classifier (random init) and fine-tuned `vae_z256` encoder classifier, trial 1 default settings, 100% labels. Written before launching any classifier run.

| Comparison | What I expect | Why |
|---|---|---|
| Fine-tuned vs supervised, 100% labels (VAL) | Within 3 macro-F1 points of each other, fine-tuned 0 to 3 points ahead. Both reach 60-75% VAL accuracy. | With about 1,100 images per class, supervised gradients can learn class features directly. The VAE objective also keeps colour and texture detail that class separation does not need. |
| Fine-tuned vs supervised, 10% labels (VAL, 3 seeds) | Fine-tuned wins by more than the larger of the two seed SDs, and the gap is larger than at 100% labels. | With about 110 images per class, a 4-stage CNN trained from scratch overfits quickly. The VAE initialisation has seen all 11,031 TRAIN images. |

**Note:** linear probes are Member 3's study and are predicted there.

---

# Predictions: M1 ResNet-type classifier trials

**Name:** Member 5  
**Date:** 8 December 2026  
**Baseline:** the randomly initialized ResNet-18-type model with AdamW, cosine decay, and learning rate `1e-3`. Written before launching any ResNet trial.

| Comparison | What I expect | Why |
|---|---|---|
| Learning rate `3e-4` vs `1e-3` | `1e-3` will reach a better validation macro-F1 within the shared step budget. | The lower rate makes smaller updates and may not fit the 10-class task as quickly. |
| Learning rate `3e-3` vs `1e-3` | `3e-3` will be less stable and likely finish with lower validation macro-F1. | The larger updates may overshoot useful solutions, especially while the cosine schedule is near its initial rate. |

All trials use the same 100% TRAIN split, augmentation, seed, and early-stopping rule; only the learning rate changes.

---

# Predictions: M2 VAE-GAN study

**Name:** Raed Hassan (Member 2)
**Date:** 18 December 2026
**Baseline:** `vaegan_default` (warm-started from frozen M1 `vae_z256` with `latent_dim = 256`, `beta = 1.0`, Hinge loss, Spectral Normalization enabled on the discriminator, `recon_weight = 1.0`, `adv_weight = 20.0`, `feat_weight = 0.0`, Adam with `vae_lr = 2e-4`, `disc_lr = 2e-4`, `beta_1 = 0.5`, 1-epoch discriminator warm-up + 5-epoch linear adversarial ramp, 50 epochs, seed 42). Each of the other five runs changes one setting at a time. Written before launching any VAE-GAN run.

| Run | What changes | What I expect | Why |
|---|---|---|---|
| `vaegan_default` (vs M1 `vae_z256`) | Adds Hinge-loss Discriminator with Spectral Norm | Slightly higher VAL pixel `mse_01` than M1 (`0.0131`), visually sharper reconstructions and prior samples, and bounded Hinge scores near `+1` / `-1`. | Pixel MSE rewards blurry averages; adding an adversarial critic pushes the decoder toward sharper edges at a small pixel-MSE cost, while Spectral Norm + warm-up keep training stable. |
| `vaegan_adv5` | Lower adversarial weight (`adv_weight = 5`) | Lower VAL `mse_01` (closer to M1 `vae_z256`) and very smooth training, but less visual sharpening. | Because pixel reconstruction is summed over 12,288 values (~643), `adv_weight = 5` gives a weak adversarial signal relative to reconstruction loss. |
| `vaegan_adv60` | Higher adversarial weight (`adv_weight = 60`) | Sharper high-frequency textures, higher VAL `mse_01`, and higher risk of hallucinated artifacts or instability. | Stronger adversarial pressure forces realism over strict pixel faithfulness and can push the decoder away from the input image. |
| `vaegan_dlr1e4` | Slower discriminator (`disc_lr = 1e-4`, TTUR) | Smoother `d_loss` curves and less risk of discriminator dominance; similar or slightly softer sharpening. | Slowing the discriminator gives the decoder more time to adapt to critic feedback, which helps if `2e-4` lets the discriminator saturate early. |
| `vaegan_fm10` | Discriminator feature-matching on (`feat_weight = 10`) | Better balance between sharpness and faithfulness (lower structural drift than `adv60`, sharper than `adv5`). | Matching the discriminator's own intermediate `8x8` feature maps aligns mid-level textures without requiring any pretrained network. |
| `vaegan_nosn` | Spectral Normalization off (`--no-use_spectral_norm`) | Unstable training: growing discriminator logits (`|D| >> 1`), discriminator dominance, or gradient spikes / visual collapse. | Hinge generator loss (`-E[D(x_fake)]`) is unbounded without a Lipschitz constraint on the discriminator, so removing Spectral Norm is expected to expose instability. |

**Note:** All six runs use TRAIN and VAL only (never TEST), log every run including failures to `results/runs/`, and will be compared on VAL reconstruction MSE, visual sample quality, training stability, and Member 1's FID monitor before freezing the final checkpoint.


## M2 - Advanced classifiers: ViT (Member 3, M3 Hassan)
Prediction (written before running any ViT trial):
- Expected VAL macro-F1 of the best ViT: about 0.58, compared with the ResNet-type model at 0.70 (expected roughly 0.10–0.15 lower than ResNet).
- Why: Unlike CNNs, a pure Vision Transformer lacks strong spatial inductive biases (locality and translation equivariance). Trained from random initialization on ~11,700 64x64 images with light augmentation (horizontal flip + 10% translation) and a 4,500-step budget, the ViT is expected to be less sample-efficient and more prone to overfitting than a residual CNN.
- Most useful of the 7 trials: patch_size=4 (vit_t04_patch4), because on 64x64 images an 8x8 patch size yields only an 8x8 grid (64 tokens), losing fine-grained local textures needed to separate our 10 ImageNet classes (e.g., agama vs. boa constrictor vs. horned viper, or Chihuahua vs. Japanese spaniel), whereas 4x4 patches produce 256 tokens that let self-attention capture finer spatial detail.
