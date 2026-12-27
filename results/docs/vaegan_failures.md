# VAE-GAN Failure Modes & Path to a Stable Run

**Owner:** Raed Hassan (Member 2 — VAE & VAE-GAN)  
**Covers:** Every VAE-GAN failure mode encountered during Milestone 2 development, why each failure happened in plain terms, the evidence from run logs and graphs, and how those lessons led directly to our final stable model (`vaegan_adv10_dlr1e4`).  
**Evidence:** All 7 run JSON records in `results/runs/vaegan_*.json`, `results/tables/vaegan_candidates_fid.csv`, `results/fid_during_training.csv`, and the figures in `results/figures/`.

---

## 1. Overview: Stable Run vs. Failure Modes

Training a VAE-GAN is a balancing act between two competing goals:
1. **Pixel reconstruction + KL (the VAE part):** keeps the generated image faithful to the real image, but tends to average out sharp details (causing blur).
2. **Adversarial Hinge loss (the Discriminator part):** pushes the decoder to make sharper, more realistic textures, but if pushed too hard — or left unchecked — it destabilizes training or creates fake grid artifacts.

All 7 trials started from the exact same frozen Milestone 1 VAE (`vae_z256`, `latent_dim=256`, VAL `FID = 226.17`, `KID = 0.1967`), used **strictly from-scratch losses** (zero pretrained networks in any loss), and ran for 50 full epochs on a Tesla T4 GPU.

![Selected Stable Run vs. Failure Modes](../figures/failure_cases.png)

### Quick Summary of Failures & Findings

| Run | What We Changed | FID (`N=2048`) ↓ | KID ↓ | Final VAL `d_loss` | Final `D(real)` / `D(fake)` | Outcome | Main Cause |
|---|---|---:|---:|---:|---:|---|---|
| `vaegan_nosn` | Spectral Norm **OFF** | `231.12` *(worse than M1)* | `0.1759` | `0.014` *(min `0.001`)* | **`+53.49`** / `-3.07` | **Hard Failure** | Unbounded Hinge logit explosion & complete D dominance |
| `vaegan_adv60` | `adv_weight = 60` | **`271.27`** *(worst overall)* | **`0.2422`** | `0.839` *(deceptive)* | `+0.53` / `-1.11` | **Visual Failure** | Heavy adversarial pressure triggers RGB checkerboard artifacts in `Conv2DTranspose(k=3, s=2)` |
| `vaegan_default` / `dlr1e4` / `fm10` | `adv_weight = 20` | `220.73` – `225.92` | `0.1629` – `0.1718` | `0.223` – `1.122` | `+0.81..+1.57` / `-1.50..-0.93` | **Partial Failure (Mild Artifacts)** | Still above the decoder's checkerboard threshold; visible RGB speckles in prior samples |
| `vaegan_adv5` | `adv_weight = 5` | `213.65` | `0.1758` | `0.034` | `+5.12` / `-1.65` | **Borderline (D Dominance)** | Clean images, but adversarial signal is too weak so D runs ahead quickly |
| **`vaegan_adv10_dlr1e4`** | **`adv_weight = 10`, `disc_lr = 1e-4`, SN ON** | **`208.98`** *(−17.2 vs M1)* | **`0.1602`** | `0.045` *(bounded)* | `+4.41` / `-1.48` | **Selected Stable Run** | Below checkerboard threshold, bounded logits, monotonic FID improvement to Ep 50 |

*(M1 baseline `vae_z256`: `FID = 226.17`, `KID = 0.1967 ± 0.0026`. All FID/KID scores measured on the exact same `N = 2,048` fixed prior vectors (`seed = 0`) against TRAIN InceptionV3 stats.)*

---

## 2. Failure Case 1 — Unbounded Logit Explosion & Discriminator Dominance (`vaegan_nosn`)

- **Run record:** `results/runs/vaegan_nosn.json`
- **Setting changed:** Turned **OFF** Spectral Normalization on the discriminator (`use_spectral_norm = false`), keeping everything else at default (`adv_weight = 20`, `disc_lr = 2e-4`).

![vaegan_nosn Training Curves](../figures/vaegan_nosn_losses.png)

### What Happened
1. **Discriminator loss collapsed to almost zero:** `train d_loss` dropped below `0.05` by Epoch 10 and hit a minimum of **`0.0010`** (`val d_loss = 0.0143` at Epoch 50).
2. **Logits exploded:** In Hinge loss, the discriminator only needs to push real images above `+1` and fake images below `-1`. Without Spectral Normalization, `D(real)` shot all the way up to **`+53.49`** on VAL (more than 50× the margin) while `D(fake)` dropped to `-3.07`.
3. **Generator received useless gradients:** `train g_adv` climbed to **`2.80`** and stayed stuck there. Because the discriminator was overwhelmingly confident, its gradient signal vanished inside the saturated Hinge margin.
4. **Resulting quality dropped below Milestone 1:** FID degraded to **`231.12`** (worse than the plain M1 VAE's `226.17`), and prior samples stayed muddy and blurry.

### Root Cause
Spectral Normalization restricts the Lipschitz constant (maximum slope) of every convolutional layer in the discriminator. Removing it removes the speed limit on the discriminator's weights, allowing it to memorize our 11,031 training images in just a few epochs and crush the generator.

### Lesson Learned
**Keep Spectral Normalization ON** in every discriminator layer. It is the single most important stabilizer for Hinge-loss VAE-GAN training on a small dataset.

---

## 3. Failure Case 2 — The "Balanced Loss" Checkerboard Trap (`vaegan_adv60`)

- **Run record:** `results/runs/vaegan_adv60.json`
- **Setting changed:** Increased the adversarial loss weight from `20` to **`60`** (`adv_weight = 60`), keeping Spectral Normalization ON.

![vaegan_adv60 Training Curves](../figures/vaegan_adv60_losses.png)

### What Happened
At first glance, the loss curve of `vaegan_adv60` looked like a textbook success:
- `train d_loss` settled right around `1.0` (`val d_loss = 0.839`),
- `D(real)` and `D(fake)` stayed tightly near the `±1` Hinge margins (`+0.53` and `-1.11`),
- `train g_adv` stayed low (`0.817`).

**However, when we evaluated FID and opened the generated images, `vaegan_adv60` turned out to be our worst failure:**
- **FID jumped to `271.27`** — **+45.1 points worse** than the plain M1 VAE (`226.17`) and **+62.3 points worse** than our final model (`208.98`).
- **KID jumped to `0.2422`** (worst of all runs).
- **VAL reconstruction worsened:** deterministic VAL MSE rose to `0.01183` (worse than M1's `0.01168`), and VAL negative ELBO rose to `834.01`.

### Visual Proof: Severe RGB Checkerboard Noise
Look at the second row (`vaegan_adv60`) of the fixed-noise prior sample grid below — the images are covered in loud green/red/black pixel grids:

![Candidate Prior Samples Comparison](../figures/vaegan_candidates_prior.png)

### Root Cause
Our Milestone 1 decoder (`src/models/vae/decoder.py`) uses `Conv2DTranspose(kernel_size=3, strides=2)` to upsample feature maps from `4×4 → 8×8 → 16×16 → 32×32 → 64×64`. Because a `3×3` kernel does not divide evenly by a stride of `2`, some output pixels receive more overlapping filter additions than their neighbors — a well-known architectural cause of **checkerboard artifacts**.

- Under plain pixel MSE (Milestone 1 VAE), the squared-error loss penalizes pixel-to-pixel zigzags, hiding the checkerboard pattern.
- Under heavy adversarial pressure (`adv_weight = 60`), the discriminator rewards high-frequency texture. The easiest way for a `Conv2DTranspose(k=3, s=2)` decoder to manufacture high-frequency patterns is to amplify its built-in checkerboard grid. That successfully fooled our small discriminator (making the loss chart look "balanced"), while destroying real image fidelity!
- Note: We deliberately did **not** rewrite `decoder.py` to `UpSampling2D + Conv2D` because Milestone 2 requires preserving exact warm-start weight compatibility with the frozen Milestone 1 `vae_z256` checkpoint.

### Lesson Learned
**Never select a GAN solely from loss curves.** A balanced discriminator loss can hide severe visual failure. Visual inspection of prior samples and FID monitoring are essential.

---

## 4. Partial Failure — Mild Checkerboards at `adv_weight = 20` (`vaegan_default`, `vaegan_dlr1e4`, `vaegan_fm10`)

- **Run records:** `results/runs/vaegan_default.json`, `results/runs/vaegan_dlr1e4.json`, `results/runs/vaegan_fm10.json`
- **What happened:** All three runs used `adv_weight = 20` (with default LR, slower `disc_lr = 1e-4`, or feature-matching `feat_weight = 10`). On paper they looked promising — all three beat M1 VAE on FID (`220.73`, `224.68`, `225.92` vs `226.17`), and `vaegan_dlr1e4` reached a very symmetric logit equilibrium (`D(real) = +1.00`, `D(fake) = -0.93`).
- **Why we rejected all three:** Inspecting rows 3–5 of `vaegan_candidates_prior.png` above shows the **same RGB speckle / checkerboard pattern** as `vaegan_adv60`, only milder. Neither lowering `disc_lr` nor adding from-scratch feature matching (`feat_weight = 10`) removed the artifacts while `adv_weight` stayed at `20`.

### Lesson Learned
For M1's `Conv2DTranspose(k=3, s=2)` decoder, **`adv_weight = 20` is already above the checkerboard artifact threshold**. To get clean images without breaking M1 weight compatibility, `adv_weight` had to be lowered below `20`.

---

## 5. Borderline Case — Weak Adversarial Signal & D Dominance (`vaegan_adv5`)

- **Run record:** `results/runs/vaegan_adv5.json`
- **Setting changed:** Lowered `adv_weight` from `20` to **`5`**, keeping `disc_lr = 2e-4` and Spectral Normalization ON.

![vaegan_adv5 Training Curves](../figures/vaegan_adv5_losses.png)

### What Happened
- Dropping `adv_weight` to `5` immediately solved the checkerboard problem (row 6 of `vaegan_candidates_prior.png` is completely clean and speckle-free), lowered FID to **`213.65`** (−12.5 vs M1), and achieved the lowest deterministic VAL MSE (`0.01141`).
- **The weakness:** Because `adv_weight = 5` is very small compared to the pixel SSE reconstruction loss (~620), the discriminator pulled ahead quickly at `disc_lr = 2e-4`: `val d_loss` fell to **`0.0336`** and `D(real)` climbed to **`+5.12`**. As a result, KID stayed relatively high (`0.1758`, worse than `vaegan_default`'s `0.1629`), showing the adversarial sharpening push was under-utilized.

---

## 6. Path to the Final Stable Run (`vaegan_adv10_dlr1e4`)

Combining the exact findings from Trials 1–6 gave a clear, hypothesis-driven prescription for **Trial #7 (`vaegan_adv10_dlr1e4`)**:

1. **Keep Spectral Normalization ON** → prevents `vaegan_nosn`'s unbounded logit explosion (`+53.5`).
2. **Set `adv_weight = 10`** → sits right in the sweet spot: **half** of the `20` checkerboard threshold (eliminating RGB speckles), while giving **double** the adversarial sharpening signal of `adv_weight = 5`.
3. **Slow the discriminator to `disc_lr = 1e-4` (TTUR)** → half of the VAE learning rate (`2e-4`), keeping discriminator updates gentler so the decoder keeps improving through all 50 epochs.
4. **Monitor FID every 5 epochs (`N = 2,048` vs TRAIN)** → verifies objectively that image quality is actually improving, not falling into a `vaegan_adv60`-style loss trap.

### Outcome of Trial #7
- **Best FID across all 7 runs:** dropped monotonically from `226.43` (Epoch 1) → **`208.98`** (Epoch 50), beating M1 `vae_z256` by **`−17.19` FID points**.
- **Best KID across all 7 runs:** **`0.1602 ± 0.0014`** (vs M1 `0.1967`).
- **Zero checkerboard artifacts** in both VAL reconstructions and prior samples, **`256/256` active latent units**, and better VAL reconstruction (`recon = 620.75`, sampled `mse_01 = 0.01263`) than M1 VAE (`643.45`, `0.01309`).
- **Honest residual note:** `val d_loss` still trends low (`0.045`) and `D(real)` rises gently to `+4.41` because `adv_weight = 10` is intentionally conservative to protect the `Conv2DTranspose(k=3, s=2)` decoder. Unlike `vaegan_nosn`, logits stay strictly bounded by Spectral Normalization and FID keeps dropping all the way to Epoch 50.

*(For the complete breakdown of every run's dynamics and the full justification of our final choice, see [vaegan_design_choice.md](vaegan_design_choice.md).)*
