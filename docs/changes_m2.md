# Milestone 2 Architecture Change Log

**Author:** Raed Hassan (Member 2 — VAE & VAE-GAN)  
**Date:** 2026-12-20  
**Scope:** Milestone 2 Step 4 (VAE-GAN Decoder Upgrade — Trial #8, `vaegan_v2_upsample`)

---

## 1. What Stayed Unchanged
- **Data splits:** Exact Milestone 1 `train_indices.csv` (`11,031`), `val_indices.csv` (`1,225`), and `test_indices.csv` (untouched during development).
- **Milestone 1 baseline VAE (`vae_z256`):** Completely untouched (`src/models/vae/encoder.py`, `src/models/vae/decoder.py`, `vae_z256.weights.h5`, SHA-256 `56f975d7...`). All M1 evaluation results remain 100% valid and reproducible.
- **Encoder architecture & latent contract:** Exact M1 encoder (`latent_dim = 256`, output `(mean, log_var)`), warm-started from frozen M1 `vae_z256_encoder.weights.h5`.
- **No pretrained networks in any loss:** Discriminator and feature-matching loss remain 100% from scratch.

## 2. What Changed for Trial #8 (`vaegan_v2_upsample`)
Only for the Milestone 2 VAE-GAN generator (keeping M1 `decoder.py` untouched), we introduced a separate decoder module in **`src/models/vae_gan/decoder_v2.py`** (`build_upsample_decoder`):
- **Replaced** `Conv2DTranspose(kernel_size=3, strides=2)` with **residual `UpSampling2D(size=2, interpolation="bilinear") + two 3×3 Conv2D + GroupNormalization(groups=8) + LeakyReLU(0.2)` blocks** (`4→8→16→32→64`) plus a `64×64` RGB refinement head (`tanh` output in `[-1, 1]`).
- **Training loss refinements (still 100% from scratch):**
  - Hybrid `0.5 * L2_SSE + 0.15 * L1_SUM` pixel reconstruction loss (sharper edges than pure L2, while still logging exact L2 `recon`, `neg_elbo`, and `mse_01` for apples-to-apples Table 2.3 comparison).
  - Properly scaled per-image L1-sum from-scratch discriminator feature matching (`feat_weight = 0.5` on D's `8×8` hidden map) paired with Hinge adversarial weight `adv_weight = 40.0` (`disc_lr = 1e-4`, `vae_lr = 2e-4`, Spectral Normalization ON).

## 3. Empirical Justification (Why This Change Was Needed)
Across Trials 1–6 (documented in `results/docs/vaegan_failures.md`), using M1's frozen `Conv2DTranspose(kernel_size=3, strides=2)` decoder exposed an architectural ceiling:
- Every run with `adv_weight >= 20` (`vaegan_default`, `vaegan_dlr1e4`, `vaegan_fm10`, `vaegan_adv60`) produced visible RGB checkerboard speckles because `kernel_size=3` does not divide evenly by `strides=2`.
- Avoiding checkerboards forced Trial #7 (`vaegan_adv10_dlr1e4`) down to `adv_weight = 10` (`~1.8%` of total VAE loss), which beat M1 VAE cleanly (`FID 208.98` vs `226.17`) but left reconstructions and samples soft.

Switching the VAE-GAN decoder to bilinear `UpSampling2D + Conv2D` removes the checkerboard failure mode so the adversarial and from-scratch feature-matching losses can actually sharpen textures.

## 4. Compatibility & Loading Helper for Downstream Members
Member 1's generation, Gaussian refitting, FID/KID, classifier agreement, and copy-check pipeline works unchanged via the 1-line drop-in loader in `src/models/vae_gan/decoder_v2.py`:

```python
from src.models.vae_gan.decoder_v2 import load_vaegan_v2_vae
vaegan = load_vaegan_v2_vae("/content/drive/MyDrive/CI Project Checkpoints/checkpoints/vaegan_v2_upsample.weights.h5")
```

This returns a standard `src.models.vae.vae.VAE` instance exposing the exact same `.encoder`, `.decoder`, `.encode()`, `.decode()`, and `.sample()` interface.
