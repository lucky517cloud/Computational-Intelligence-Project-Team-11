# VAE network architecture

**Owner:** Raed Hassan (Member 2, VAE & VAE-GAN)
**Diagram:** `results/figures/arch_vae.png`
**Counts:** `results/tables/vae_param_counts.csv`. Both are made by `scripts/arch_vae.py` from the real model code (`src/models/vae/`), so they always match the code.

## 1. Overview

The VAE has two networks: an **encoder** that compresses an image into a small latent vector, and a **decoder** that rebuilds the image from it. The chosen VAE (`vae_z256`) has a latent size of 256.

- **Input:** an image of shape 64 × 64 × 3, values in [-1, 1].
- **Encoder output:** two vectors of size 256, the mean $\mu$ and the log-variance $\ell$.
- **Sampling:** $z = \mu + e^{\ell/2} \odot \varepsilon$, with $\varepsilon \sim \mathcal{N}(0, I)$. This step has no weights.
- **Decoder output:** a reconstruction of shape 64 × 64 × 3, values in [-1, 1] (the last layer is `tanh`).

## 2. Layers (latent size 256)

All convolutions use a 3 × 3 kernel, stride 2 and "same" padding, followed by ReLU. There is no batch normalization and no dropout.

**Encoder**

| Layer | Output size | Parameters |
|---|---|---|
| Input image | 64 × 64 × 3 | 0 |
| Conv, 32 filters | 32 × 32 × 32 | 896 |
| Conv, 64 filters | 16 × 16 × 64 | 18,496 |
| Conv, 128 filters | 8 × 8 × 128 | 73,856 |
| Conv, 256 filters | 4 × 4 × 256 | 295,168 |
| Flatten | 4096 | 0 |
| Dense, mean | 256 | 1,048,832 |
| Dense, log-variance | 256 | 1,048,832 |
| **Encoder total** | | **2,486,080** |

**Decoder**

| Layer | Output size | Parameters |
|---|---|---|
| Input z | 256 | 0 |
| Dense + ReLU | 4096 | 1,052,672 |
| Reshape | 4 × 4 × 256 | 0 |
| Transposed conv, 128 filters | 8 × 8 × 128 | 295,040 |
| Transposed conv, 64 filters | 16 × 16 × 64 | 73,792 |
| Transposed conv, 32 filters | 32 × 32 × 32 | 18,464 |
| Transposed conv, 3 filters, `tanh` | 64 × 64 × 3 | 867 |
| **Decoder total** | | **1,440,835** |

**Whole VAE: 3,926,915 parameters.**

## 3. Parameter counts for the three latent sizes in the study

| Latent size | Encoder | Decoder | Total |
|---|---|---|---|
| 64 | 912,832 | 654,403 | 1,567,235 |
| 128 | 1,437,248 | 916,547 | 2,353,795 |
| **256 (chosen)** | **2,486,080** | **1,440,835** | **3,926,915** |

Only the three dense layers depend on the latent size $d$: the two encoder heads with $2\,(4096\,d + d)$ weights, and the decoder's first layer with $4096\,d + 4096$ weights. These dense layers hold most of the parameters. At latent size 256 they are 84% of the encoder and 73% of the decoder. The convolutional layers do not change between runs.

## 4. Trained from scratch, frozen or fine-tuned

- **VAE training (Milestone 1):** every layer of the encoder and the decoder is **trained from scratch**. No pretrained weights are used anywhere, and no layer is frozen.
- **After selection:** the chosen VAE is frozen as a checkpoint and is not retrained in Milestone 2 unless a change is documented in `docs/changes_m2.md`. Under the project plan, the frozen probes use its encoder without changing it, and the fine-tuned encoder updates a copy of it.
- **Checkpoint:** the weights and their SHA-256 hash are listed in `results/checkpoints.csv`. The encoder must be built with latent size 256 before its weights are loaded.
