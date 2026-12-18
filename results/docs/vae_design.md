# VAE design note

**Owner:** Raed Hassan (Member 2, VAE & VAE-GAN)
**Covers:** the likelihood, the loss scaling, the six-run study, the chosen VAE and its criterion, and posterior collapse.
**Evidence:** the six run records in `results/runs/`, Table 1.2 (`results/tables/table_1_2_vae_settings.csv`), `results/figures/vae_curves.png` and `results/vae_selected.json`. All results below are measured on VAL.

## 1. The model in short

The VAE has an **encoder** and a **decoder**, both built from scratch with no pretrained weights.

- The encoder takes a 64×64×3 image and outputs two vectors: a mean $\mu$ and a log-variance $\ell$, each with one value per latent dimension.
- We sample the latent vector with the reparameterization trick: $z = \mu + e^{\ell/2} \odot \varepsilon$, where $\varepsilon \sim \mathcal{N}(0, I)$. This keeps the sampling step differentiable.
- The decoder turns $z$ back into a 64×64×3 image. Its last layer is `tanh`, so outputs stay in [-1, 1], the same range as the input images.
- Training uses the Adam optimizer.

## 2. The likelihood

The decoder gives a reconstruction $\hat{x}$ for an image $x$. We assume the real image is the reconstruction plus Gaussian noise with a **fixed** variance $\sigma^2$ (the variance is not learned):

$$p(x \mid z) = \mathcal{N}(x;\ \hat{x}(z),\ \sigma^2 I)$$

Taking the negative log gives

$$-\log p(x \mid z) = \frac{1}{2\sigma^2}\,\lVert x - \hat{x}\rVert^2 + \text{const}$$

We use $\sigma^2 = 0.5$, so the factor $\frac{1}{2\sigma^2}$ is exactly 1:

$$L_{\text{recon}} = \lVert x - \hat{x}\rVert^2 = \sum_{i=1}^{12288} (x_i - \hat{x}_i)^2$$

An image has 64 × 64 × 3 = 12,288 values, so this is a **sum of squared errors over all pixel values** of one image.

**Why this likelihood**

- It is simple and standard, and it gives a plain pixel error that is easy to report (`mse_01`).
- It matches the data: images are in [-1, 1] and the decoder ends in `tanh`.

**Two things to know**

- A fixed-variance Gaussian is known to give **blurry** reconstructions, because it rewards the average of possible images. We see this in `results/figures/reconstructions_val.png`.
- We drop the additive constant, which is $\frac{12288}{2}\ln(2\pi\sigma^2) = 6144 \ln \pi \approx 7{,}033$ nats per image. This does not affect training. It does mean our "negative ELBO" values are only comparable **with each other**, not with numbers from other papers.

## 3. Loss scaling

The total loss for one image is

$$L = L_{\text{recon}} + \beta \, L_{\text{KL}}, \qquad L_{\text{KL}} = -\frac{1}{2}\sum_{j=1}^{d}\left(1 + \ell_j - \mu_j^2 - e^{\ell_j}\right)$$

where $d$ is the latent size and $\beta$ is the weight of the KL term. We average $L$ over the images in a batch.

**Both terms are sums, not means.** The reconstruction term is summed over the 12,288 pixel values and the KL term is summed over the $d$ latent dimensions.

**Why sums**

- Both terms then count the same thing: an amount per image, in the same units.
- With $\beta = 1$, the loss is the true negative ELBO. If we used means, the reconstruction term would shrink by a factor of 12,288 and the KL term by a factor of $d$, and $\beta = 1$ would no longer mean "the real ELBO".

**Other scaling details**

- **Negative ELBO** is always $L_{\text{recon}} + L_{\text{KL}}$, with $\beta = 1$, whatever $\beta$ a run was trained with. This is the quantity we compare across runs.
- **Pixel error on the [0, 1] scale** is reported as `mse_01`. Mapping [-1, 1] to [0, 1] divides each error by 2, so a squared error by 4:

$$\text{mse\_01} = \frac{L_{\text{recon}}}{4 \cdot 12288}$$

  For the default run, $675.9 / (4 \cdot 12288) = 0.01375$, which matches the run record.
- **KL warm-up** changes $\beta$ slowly over the first epochs. With warm-up on, in epoch $t$ (counting from 1) the weight is

$$\beta_t = \beta \cdot \min\!\left(1, \frac{t}{10}\right)$$

  so it reaches its full value at epoch 10. With warm-up off, $\beta$ is at its full value from the start. During warm-up, `loss` is not comparable between epochs, so we compare epochs with the negative ELBO.

## 4. Default settings

| Setting | Value |
|---|---|
| Latent size | 128 |
| Beta | 1 |
| KL warm-up | on, 10 epochs |
| Epochs | 50 |
| Batch size | 128 |
| Learning rate | 0.001 (Adam) |
| Seed | 42 |

These are **common starting values and were not tuned.** They are the reference point of the study, and the study then changes one setting at a time. Every run used one seed (42) and the same data, so results are single-seed results.

## 5. The six-run study

All six runs use the same 50-epoch budget, the same data (all TRAIN images for training, VAL for evaluation) and the same default settings, except for **one change per run**. All six ran on a Tesla T4 and took about 2 minutes each (126 to 138 s).

| Run | What changes from the default |
|---|---|
| `vae_default` | Nothing |
| `vae_z64` | Latent size 64 |
| `vae_z256` | Latent size 256 |
| `vae_beta0.5` | Beta 0.5 |
| `vae_beta4` | Beta 4 |
| `vae_nowarm` | KL warm-up off |

The project asks for two other latent sizes, two other values of beta (with $\beta = 1$ among the three), and warm-up on or off. We picked half and double the default latent size, and a beta below 1 and one above 1.

**Results on VAL** (negative ELBO uses $\beta = 1$ for every run; lower is better):

| Run | Neg. ELBO | Recon | KL | MSE (0-1) | Active units | Time (s) | Peak GPU memory (MB) |
|---|---|---|---|---|---|---|---|
| `vae_default` | 844.2 | 675.9 | 168.3 | 0.0138 | 128 / 128 | 131.8 | 1664 |
| `vae_z64` | 970.8 | 846.8 | 124.0 | 0.0172 | 64 / 64 | 126.1 | 1660 |
| `vae_z256` | **822.4** | 643.4 | 178.9 | 0.0131 | 256 / 256 | 138.2 | 1678 |
| `vae_beta0.5` | 874.7 | 640.7 | 234.0 | 0.0130 | 128 / 128 | 134.9 | 1664 |
| `vae_beta4` | 949.7 | 879.9 | 69.8 | 0.0179 | 123 / 128 | 133.6 | 1664 |
| `vae_nowarm` | 852.9 | 687.0 | 165.9 | 0.0140 | 128 / 128 | 132.3 | 1664 |

**What the study shows**

- **Latent size:** 64 is clearly worse than 128 (15% worse negative ELBO). 256 is slightly better than 128 (2.6% better). `vae_z64` also overfits: its VAL negative ELBO was lowest around epoch 20 and then rose while training kept improving.
- **Beta:** a smaller beta (0.5) gives better reconstruction and a higher KL. A larger beta (4) gives worse, blurrier reconstruction and a much lower KL. Both score worse than the default on the negative ELBO, because they were trained on a different objective and the score always uses $\beta = 1$.
- **KL warm-up:** switching it off changed the final negative ELBO by about 1%, which we treat as no clear difference.

## 6. Chosen VAE and its criterion

**Chosen VAE: `vae_z256`** (latent 256, $\beta = 1$, warm-up on).

**VAL criterion: the lowest negative ELBO on VAL, computed with $\beta = 1$, at the end of training.**

We use the negative ELBO because it is the only measure that means the same thing for all six runs. `loss` depends on each run's own beta, and `recon` alone ignores the cost of the latent.

**Why `vae_z256` won**

- It has the lowest negative ELBO: 822.4, against 844.2 for the default.
- Its VAL-to-training gap is the smallest of the beta = 1 runs with warm-up (about 75, against about 100 for the default and about 169 for `vae_z64`).
- It costs almost nothing extra: +4.9% training time and +14 MB of GPU memory compared with the default.
- All its latent units are active (see section 7).

**Cautions**

- The gap to the default is small (2.6%). Each run used one seed, so a second seed could change it. In the last 10 epochs the VAL negative ELBO moved by only about 4 to 6 points within a run, much less than the 22-point gap, but that is epoch-to-epoch noise, not seed-to-seed noise.
- The criterion favours runs trained with $\beta = 1$ by design. `vae_beta0.5` reconstructs slightly better in pixel terms but cannot win on this criterion.

**Frozen:** this VAE is not retrained or replaced in Milestone 2 unless the change is documented in `docs/changes_m2.md`. The checkpoint and its SHA-256 hash are listed in `results/checkpoints.csv`. Anyone loading its encoder must use latent size 256.

## 7. Posterior collapse

**What it is.** For each image the encoder gives a distribution over $z$. In posterior collapse, that distribution for some dimension (or for all of them) becomes the same as the prior $\mathcal{N}(0, I)$ for every image. The dimension then carries no information about the image, and the decoder ignores it.

**How we measured it**

1. **Active units.** A latent dimension $j$ is *active* if the variance of its posterior mean across the VAL images is above 0.01:

$$\operatorname{Var}_{x \in \text{VAL}}\left[\mu_j(x)\right] > 0.01$$

2. **The KL term.** If everything collapsed, the KL would be close to zero.

**What we saw**

- **`vae_beta4` showed partial collapse.** 5 of its 128 units were inactive, and its KL fell to 69.8, less than half the default (168.3). The other 123 units stayed active, and the reconstructions were still recognisable, only blurrier.
- **The other five runs showed no inactive units.** All units were active in `vae_default` (128), `vae_z64` (64), `vae_z256` (256), `vae_beta0.5` (128) and `vae_nowarm` (128).
- **No run came close to full collapse.** The KL never went near zero.
- **KL warm-up was not needed to avoid collapse in this study.** Without warm-up, the KL started low (44 in epoch 1, against 146 with warm-up) and then climbed steadily to 166, close to the default's 168.
- **A dip in KL during warm-up is not collapse.** In the default run the KL peaked at 201 in epoch 2 and fell to about 152 by epoch 12, as beta rose to 1.

**For the chosen VAE (`vae_z256`):** all 256 units are active. The total KL grew only 6% when the latent size doubled from 128 to 256 (168.3 to 178.9), so the average KL per dimension fell from about 1.31 to about 0.70 nats. This suggests the extra dimensions carry little information each. That is our reading of the numbers, not a measurement.

## 8. Limits of this study

- **One seed per run.** Large gaps (`vae_z64`, `vae_beta4`, `vae_beta0.5`) are probably real. Small gaps (`vae_z256` against `vae_default`, `vae_nowarm` against `vae_default`) may not be.
- **The active-unit test is loose.** It shows that a dimension varies across images, not how much information it carries. "All units active" does not prove every unit is useful. A per-unit KL analysis on the frozen VAE would test this, and it has not been done.
- **Evaluation noise.** The VAE samples a random $z$ when it is evaluated, so the reconstruction term changes slightly from one evaluation to another. The numbers above are the ones stored in the run records.
- **Defaults were not tuned**, so a different default might give a different ranking.
