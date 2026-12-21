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

---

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

# Predictions: M2 VAE vs. VAE-GAN representation (Table 2.4)

**Name:** Hassan (Member 3)
**Date:** 21 December 2026
**Baseline:** linear probe on the frozen M1 VAE encoder (`probe_linear_t7`, VAL macro-F1 0.4035).
Written before the VAE-GAN encoder is probed or compared.

| Comparison | What I expect | Why |
|---|---|---|
| Linear probe, VAE-GAN encoder vs. VAE encoder (VAL macro-F1) | About the same: within ±0.03 of 0.40, maybe slightly higher. | The VAE-GAN is warm-started from `vae_z256` and keeps the same reconstruction and KL terms (β = 1); the adversarial loss acts on the decoder output, so the encoder only changes through gradients passed back through the decoder. Sharper textures may add a little class information, but the probe accuracy should not move much. |
| Active units | Still all (or nearly all) 256. | KL weight is unchanged, so there is no extra pressure to switch dimensions off. |
| Linear CKA between the two sets of VAL means | High (above 0.8). | Same start point and a short adversarial fine-tune: the geometry of the latent space should mostly survive. |
| Same-image reconstructions | VAE-GAN sharper edges and textures, pixel MSE about equal or slightly lower. | Member 2 already measured VAL MSE 0.0114 vs. 0.0131; the discriminator penalises blur. |
| Same-pair interpolations | Both smooth; VAE-GAN intermediate images sharper but possibly with texture artefacts in the middle of the path. | The decoder was pushed to make realistic images even for latents between two classes. |

The probe settings are reused unchanged from the VAE probe (no new search); TRAIN/VAL only until the
single TEST evaluation.

---

<!-- Restored verbatim from commit f0de14b (written and pushed before any ViT trial ran). A later merge dropped it from this file. -->

## M2 - Advanced classifiers: ViT (Member 3, M3 Hassan)
Prediction (written before running any ViT trial):
- Expected VAL macro-F1 of the best ViT: about 0.58, compared with the ResNet-type model at 0.70 (expected roughly 0.10–0.15 lower than ResNet).
- Why: Unlike CNNs, a pure Vision Transformer lacks strong spatial inductive biases (locality and translation equivariance). Trained from random initialization on ~11,700 64x64 images with light augmentation (horizontal flip + 10% translation) and a 4,500-step budget, the ViT is expected to be less sample-efficient and more prone to overfitting than a residual CNN.
- Most useful of the 7 trials: patch_size=4 (vit_t04_patch4), because on 64x64 images an 8x8 patch size yields only an 8x8 grid (64 tokens), losing fine-grained local textures needed to separate our 10 ImageNet classes (e.g., agama vs. boa constrictor vs. horned viper, or Chihuahua vs. Japanese spaniel), whereas 4x4 patches produce 256 tokens that let self-attention capture finer spatial detail.
# Predictions: M2 efficient CNN trials

**Name:** Aya Mohamed Hasan (Member 4)
**Date:** 21 December 2026
**Baseline:** `effnet_t01_default` (MBConv inverted residuals with depthwise separable convolutions and squeeze-and-excitation, `width_mult = 1.0`, AdamW, `lr = 1e-3`, `weight_decay = 1e-4`, cosine schedule, `dropout_rate = 0.2`, 100% TRAIN labels, seed 42). Written before launching any efficient CNN trial.

| Run | What changes | What I expect | Why |
|---|---|---|---|
| `effnet_t02_lr3e-3` | Learning rate `3e-3` vs `1e-3` | Similar or slightly faster initial convergence, slightly noisier final `VAL` macro-F1 | BatchNorm stabilizes larger updates on depthwise-separable blocks, though `3e-3` may overshoot late in the 4,500-step budget. |
| `effnet_t03_lr3e-4` | Learning rate `3e-4` vs `1e-3` | Lower `VAL` macro-F1 within 4,500 steps | Smaller updates underfit slightly within the fixed step ceiling, matching the M1 supervised/ResNet LR trend. |
| `effnet_t04_w125` | Width multiplier `1.25` vs `1.0` | Highest `VAL` macro-F1 among the 4 trials (+1 to +2 points over `t01`), still ~5x fewer parameters than ResNet | Extra channel capacity improves fine-grained reptile/dog separation at 64x64 while depthwise convolutions keep overfitting low. |

All trials use the exact same 100% TRAIN split, augmentation, 4,500-step budget, early-stopping rule on `val_loss`, and seed 42.

---

# Predictions: M2 synthetic augmentation study

**Name:** Aya Mohamed Hasan (Member 4)
**Date:** 21 December 2026
**Baseline:** `ratio = 0` (real labelled images only) at 10% TRAIN labels (~1,103 real images across 3 seeds: 42, 123, 456) and 100% TRAIN labels, using the frozen M1 fine-tuned encoder (`finetune_t03_lr1e-3`) and the selected M2 classifier. Written before launching any augmentation run.

| Comparison | What I expect | Why |
|---|---|---|
| Ratio `1.0` (and `0.5`) vs Ratio `0` at 10% labels (3 seeds) | Modest positive gain (+1 to +3 macro-F1 points) if VAE-GAN samples have strong class agreement, or a statistical tie within seed spread | With ~110 real images per class, class-balanced synthetic samples add intra-class variation; however, class Gaussians fitted on only ~110 codes per class can introduce off-class noise. |
| Ratio `1.0` vs Ratio `0` at 100% labels | No meaningful gain (within seed spread) or slight drop | With ~1,103 real images per class, real visual diversity already saturates the classifier, and imperfect generated textures can dilute clean gradients. |

All runs keep hyperparameters, augmentation, early stopping, and the 4,500-step budget fixed; at 10% labels, synthetic sets are conditioned strictly on the labelled 10% subset.

### Addendum: Efficient CNN Trials `t05`–`t08` (21 December 2026)

Written after observing `t01`–`t04` on `VAL` (where `effnet_t02_lr3e-3` reached `0.7713` macro-F1 vs `0.6910` at `1e-3`). Never touching `TEST`.

| Run | What changes | What I expect | Why |
|---|---|---|---|
| `effnet_t05_lr5e-3` | `optimizer.learning_rate = 0.005` | Close to `t02` (`0.76`–`0.78` macro-F1), possibly slightly noisier | Depthwise separable blocks benefit from higher LR, though `5e-3` approaches the upper stability edge of cosine AdamW. |
| `effnet_t06_lr3e-3_w125` | `learning_rate = 0.003` + `width_mult = 1.25` | Highest `VAL` macro-F1 (`0.775`–`0.785`) | With `lr = 3e-3` preventing early stalling, the wider `1.25x` channels can utilize their extra capacity. |
| `effnet_t07_lr3e-3_drop0.3` | `learning_rate = 0.003` + `dropout_rate = 0.3` | Within ±0.5 macro-F1 points of `t02` | Slightly stronger head dropout regularizes late steps without hurting peak convergence. |
| `effnet_t08_lr3e-3_nose` | `learning_rate = 0.003` + `se_ratio = 0.0` | 1 to 2 macro-F1 points lower than `t02` | Removing Squeeze-and-Excitation removes channel-wise feature recalibration across MBConv stages. |
