# Member 3 (Hassan) — Milestone 2 ViT Design Note & Report Draft

**Author:** Hassan (Member 3 — Latent Analysis & Comparison)  
**Branch:** `Milestone2`  
**Status:** All Member 3 experiments, figures, cost measurements, and single TEST evaluations (`vit_t04_patch4`, `probe_linear_vaegan`) are complete across Tables 2.1, 2.4, and 2.6; `[TBD]` remains only for teammates' still-pending TEST rows (ResNet/Efficient CNN) and the optimiser-study winner's unrecorded inference timing / GPU name.

---

## 1. ViT Design Note for 64×64 Images

### 1.1 Architectural Adaptation (`src/models/classifiers/vit.py`)

Standard Vision Transformers (Dosovitskiy et al., 2021) assume 224×224 inputs, 16×16 patches, and ImageNet-scale pretraining. Training a ViT from random initialization on our 10-class, 64×64 dataset (~11,031 TRAIN images, 1,225 VAL images) requires scaling both the tokenization geometry and model capacity:

- **Input/Output contract (ICD-compliant):** `(N, 64, 64, 3)` NHWC `float32` in `[-1, 1]` → `(N, 10)` raw class logits trained with `SparseCategoricalCrossentropy(from_logits=True)` inside the shared `Trainer`. Nothing is pretrained or frozen.
- **Patch tokenization (`patch_size = 8` vs. `4`):** A strided `Conv2D(embed_dim, kernel_size=patch_size, strides=patch_size, padding="valid")` linearly projects each non-overlapping patch into a `d`-dimensional token:
  - `patch_size = 8` produces an `8 × 8` grid = **64 patch tokens** (`65` tokens with `[CLS]`).
  - `patch_size = 4` produces a `16 × 16` grid = **256 patch tokens** (`257` tokens with `[CLS]`).
- **Pre-LayerNorm Transformer blocks:** A learnable `[CLS]` token (`TruncatedNormal(0.02)`) is prepended and learnable 1D position embeddings (`TruncatedNormal(0.02)`) are added before embedding dropout. Each of the `depth` encoder blocks applies pre-LN normalization (`LayerNorm(eps=1e-6)`) before Multi-Head Self-Attention and before the two-layer GELU MLP (`hidden_dim = embed_dim × mlp_ratio`), with residual skip connections around both sub-layers. Pre-LN stabilizes gradient flow from random initialization without requiring a dedicated warmup schedule over a short 4,500-step budget.
- **Regularization without double weight decay:** Dropout (`dropout_rate = 0.1` default) is applied after embeddings, attention projection, and both MLP layers. Weight decay is delegated strictly to **AdamW (`weight_decay = 0.05`)** with cosine decay (`alpha = 0.01`, default `lr = 5e-4`). No Keras L2 kernel regularizers are added to layers, avoiding double-decaying weights (which would mix decoupled AdamW decay with L2 gradient penalties).
- **Shared training protocol (`configs/vit_trials.yaml`):** Batch size `128`, shared augmentation (random horizontal flip + 10% translation), `4,500`-step ceiling, validation every `90` steps, early stopping patience `5` on `val_loss`, seed `42`, max `8` trials (`7` run, `1` held in reserve).

### 1.2 Parameter Count Breakdown (`vit_t04_patch4`, Best Trial)

From `build_vit_classifier(patch_size=4, embed_dim=128, depth=6, num_heads=4, mlp_ratio=2.0)` (visualized in `results/figures/arch_vit.png` via `scripts/arch_vit.py`):

| Component | Output Shape | Parameters | Notes |
|---|---|---:|---|
| Input image | `(N, 64, 64, 3)` | 0 | `float32` in `[-1, 1]` |
| Patch embedding (`Conv2D 4×4, stride 4, 128`) | `(N, 16, 16, 128)` → `(N, 256, 128)` | 6,272 | `4×4×3×128 + 128` |
| Learnable `[CLS]` token | `(N, 257, 128)` | 128 | `1 × 128` |
| Learnable position embedding + Dropout(0.1) | `(N, 257, 128)` | 32,896 | `257 × 128` |
| 6 × Pre-LN Transformer blocks (`4` heads, `key_dim=32`, MLP `128→256→128`) | `(N, 257, 128)` | 794,880 | `6 × (512 LN + 66,048 MHA + 65,920 MLP)` |
| Final `LayerNorm` | `(N, 257, 128)` | 256 | `2 × 128` |
| `[CLS]` slice + Linear head (`Dense(10)`) | `(N, 10)` | 1,290 | `128 × 10 + 10` (raw logits) |
| **Total (all trainable, random init)** | — | **835,722** | +6,144 vs. `patch_size=8` (829,578) |

Switching from `patch_size = 8` (`829,578` params) to `patch_size = 4` (`835,722` params) changes total parameter count by only `+0.74%` (`-18,432` in patch projection, `+24,576` in position embeddings), while increasing sequence length `3.95×` (`65 → 257`) and attention matrix entries `15.6×` (`65² = 4,225 → 257² = 66,049` per head per layer).

### 1.3 All Seven ViT Trials and Why `vit_t04_patch4` Won on VAL

All runs are logged in `results/runs/vit_t0*.json` (selected checkpoint SHA-256 registered in `results/checkpoints.csv`: `13b27323818787fc6f38c405081faaf156bb94c652ef34d89293a9752a24f269`).

| Trial ID | Single Change from Default | Params | Steps (Best) | Status | VAL Acc | VAL Macro-F1 | Train Time (s) | Peak GPU (MB) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `vit_t01_default` | `p=8, d=128, L=6, h=4, drop=0.1, lr=5e-4` | 829,578 | 3,690 (3,240) | early_stopped | 0.5976 | 0.5988 | 720.6 | 1,215.6 |
| `vit_t02_lr3e-4` | `learning_rate = 3e-4` | 829,578 | 2,880 (2,430) | early_stopped | 0.5673 | 0.5673 | 563.3 | 1,282.2 |
| `vit_t03_lr1e-3` | `learning_rate = 1e-3` | 829,578 | 3,690 (3,240) | early_stopped | 0.6073 | 0.6060 | 742.1 | 1,309.4 |
| **`vit_t04_patch4`** | **`patch_size = 4` (256 patch tokens)** | **835,722** | **2,790 (2,340)** | **early_stopped** | **0.6367** | **0.6365** | **1,201.4** | **3,735.2** |
| `vit_t05_dropout0.2` | `dropout_rate = 0.2` | 829,578 | 4,410 (3,960) | early_stopped | 0.5861 | 0.5844 | 858.6 | 1,354.4 |
| `vit_t06_wider` | `embed_dim = 192, num_heads = 6` | 1,834,186 | 2,880 (2,430) | early_stopped | 0.5804 | 0.5791 | 699.5 | 1,688.7 |
| `vit_t07_shallower` | `depth = 4` | 564,618 | 4,500 (4,410) | completed | 0.6049 | 0.6050 | 759.5 | 1,164.4 |

**Why `vit_t04_patch4` won:**
1. **Spatial resolution bottleneck at `64×64`:** An `8×8` patch averages away local scale, eye, and texture cues needed to distinguish visually close classes in our card (e.g., *agama* vs. *boa constrictor* vs. *horned viper*, and *Chihuahua* vs. *Japanese spaniel*). Reducing `patch_size` to `4` quadruples spatial token density (`64 → 256` patches), yielding a **+0.0377 VAL macro-F1** jump over `vit_t01_default` (`0.5988 → 0.6365`) — more than 5× larger than the next-best single change (`vit_t03_lr1e-3`, `+0.0072`).
2. **Capacity vs. data size:** Making the ViT wider (`vit_t06_wider`, `1.83M` params) degraded VAL macro-F1 to `0.5791` (`-0.0197` vs. default) because extra attention/MLP width overfit faster on ~11k images, whereas reducing depth (`vit_t07_shallower`, `564k` params) slightly improved generalization (`0.6050`).
3. **Convergence and compute trade-off:** `vit_t04_patch4` reached its best validation loss earliest (`step 2,340`), but quadratic self-attention over `257` tokens raised peak GPU memory by **3.07×** (`1,215.6 → 3,735.2` MB) and wall-clock training time by **1.67×** (`720.6 → 1,201.4` s) despite stopping 900 steps earlier than `vit_t01_default`.

---

## 2. Ready-to-Paste Report Sections (Milestone 2)

### 2.1 Section A — Vision Transformer & Table 2.1 Comparison

#### Methods (ViT)
We implemented a compact pre-LayerNorm Vision Transformer (`src/models/classifiers/vit.py`) trained strictly from random initialization on the shared 64×64 RGB TRAIN split (`[-1, 1]`). Images are split into non-overlapping square patches via a strided `Conv2D` projection, prepended with a learnable `[CLS]` token, and summed with learnable 1D position embeddings. The token sequence passes through `L` pre-LN Transformer encoder blocks (multi-head self-attention and a GELU two-layer MLP with expansion ratio `2.0`, both wrapped in dropout and residual skip connections), followed by a final `LayerNorm` and a linear classification head on the `[CLS]` representation. To avoid decaying weights twice, regularization combines dropout (`0.1`) with decoupled AdamW weight decay (`weight_decay = 0.05`) under a cosine learning-rate schedule (`alpha = 0.01`), with no additional L2 layer penalties. All seven hyperparameter trials (`configs/vit_trials.yaml`, within the 8-trial limit) shared the exact same augmentation (horizontal flip + 10% translation), batch size (`128`), early-stopping rule (`patience = 5` on `val_loss`, evaluated every `90` steps), seed (`42`), and `4,500`-step ceiling as every other classifier. Model selection used VAL macro-F1 exclusively.

#### Architecture (ViT)
Figure `results/figures/arch_vit.png` diagrams the selected ViT (`vit_t04_patch4`). It maps `(N, 64, 64, 3)` inputs through a `4×4` stride-`4` patch embedding (`6,272` parameters) into `256` tokens of width `128`, prepends `[CLS]` (`128` parameters), adds learnable position embeddings (`32,896` parameters), processes the `257 × 128` sequence through `6` pre-LN Transformer blocks (`4` attention heads, `key_dim = 32`, MLP `128 → 256 → 128`; `132,480` parameters per block, `794,880` total), applies a final `LayerNorm` (`256` parameters), and outputs `10` raw logits from a `128 → 10` linear head (`1,290` parameters). Total size is **835,722 trainable parameters**, all trained from scratch with no pretrained or frozen layers.

#### Results & Interpretation (Table 2.1 and Training Curves)
**Starting from our preregistered prediction (`results/predictions.md`, committed before any ViT run in commit `f0de14b`):** Member 3 predicted that the best from-scratch ViT would reach roughly `0.58` VAL macro-F1—about `0.10–0.15` below the residual CNN—because a pure Transformer lacks convolutional locality and translation-equivariance inductive biases when trained from scratch on ~11k 64×64 images with light augmentation; Member 3 also predicted that `vit_t04_patch4` (`patch_size = 4`) would be the strongest of the seven trials by preserving fine local textures lost in an `8×8` patch grid.

Both predictions were confirmed in substance (exact figures from `results/tables/table_2_1_report.csv` and `results/figures/classifier_curves.png`):

| Model | From | Selected Run | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Trainable Params | Train (s) | Infer VAL (s) | Peak GPU (MB) | Best of 3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Linear probe (frozen VAE encoder) | M1 (reused) | `probe_linear_t7` | 0.4041 | 0.4035 | 0.3880 | 0.3809 | 2,570 | 20.4 | 0.202 | 28.7 | n/a |
| MLP probe (frozen VAE encoder) | M1 (reused) | `probe_mlp_t5` | 0.4449 | 0.4463 | 0.4380 | 0.4368 | 136,714 | 11.4 | 0.290 | 26.0 | n/a |
| Fine-tuned encoder | M1 (reused) | `finetune_t03_lr1e-3` | 0.6596 | 0.6665 | 0.6200 | 0.6207 | 1,439,818 | 236.6 | 0.103 | 1,700.2 | n/a |
| Supervised baseline | M1 (reused) | `supervised_t07_h512` | 0.6808 | 0.6862 | 0.6440 | 0.6436 | 1,573,962 | 258.5 | 0.149 | 1,697.5 | n/a |
| Pretrained reference (upper reference, TEST only) | M1 (reused) | `ref_t5` | 0.9363* | 0.9375* | 0.9460 | 0.9458 | 23,608,202 | 477.2 | 1.541 | 6,254.2 | n/a |
| Residual CNN (ResNet-type, from scratch) | M1 (reused) | `resnet_t02_lr1e-3` | 0.7682 | 0.7751 | `[TBD]` | `[TBD]` | 2,802,410 | 676.7 | 0.641 | 2,017.1 | |
| **Efficient CNN (from scratch)** | **M2** | **`effnet_t08_lr3e-3_nose`** | **0.7755** | **0.7817** | **`[TBD]`** | **`[TBD]`** | **476,362** | **608.8** | **0.731** | **1,669.0** | **yes** |
| Vision Transformer (ViT, from scratch) | M2 | `vit_t04_patch4` | 0.6367 | 0.6365 | 0.6140 | 0.6134 | 835,722 | 1,201.4 | 1.579 | 3,735.2 | |

*\*`ref_t5` was pretrained on all ILSVRC-2012 training images (including our TRAIN and VAL splits), so its VAL scores are optimistic; it is treated strictly as an upper reference and compared with other models on TEST only.*

- **Trial selection and ViT vs. M2 CNNs:** `vit_t04_patch4` achieved `0.6367` VAL accuracy and `0.6365` VAL macro-F1—higher than the predicted `0.58`, and clearly the strongest ViT trial (`+0.0377` macro-F1 over `vit_t01_default` at `0.5988`). Even so, it landed `0.1386` macro-F1 below the Residual CNN (`resnet_t02_lr1e-3`, `0.7751`) and `0.1452` below the winning Efficient CNN (`effnet_t08_lr3e-3_nose`, `0.7817`), right inside the predicted `0.10–0.15` gap. Efficient CNN narrowly outperformed ResNet (`+0.0066` VAL macro-F1) with nearly 6× fewer parameters and is selected as the classifier for the Milestone 2 optimiser and augmentation studies.
- **Comparison with Milestone 1 classifiers and TEST evaluation:** Both convolutional M2 models surpassed the M1 supervised baseline (`0.6862`) and fine-tuned VAE encoder (`0.6665`) by ~`0.09–0.12` VAL macro-F1, demonstrating the value of residual connections and depthwise-separable inverted bottlenecks. By contrast, the from-scratch ViT (`0.6365` VAL macro-F1) trailed even the plain 4-stage M1 supervised CNN (`0.6862`, `-0.0497`) and fine-tuned VAE encoder (`0.6665`, `-0.0300`), while remaining well ahead of the frozen-encoder linear (`0.4035`) and MLP (`0.4463`) probes. On the single final TEST evaluation (`results/test/vit_t04_patch4_test.json`; confusion matrix `results/figures/vit_t04_patch4_test_confusion.png`), `vit_t04_patch4` reached **`0.6140` TEST accuracy and `0.6134` TEST macro-F1**—a modest `-0.0231` macro-F1 gap relative to VAL (`0.6365`), placing it just below the M1 fine-tuned encoder (`0.6207`) and supervised baseline (`0.6436`), and `0.3324` below the pretrained ResNet50 upper reference (`ref_t5`, `0.9458` TEST macro-F1). Its most confused pair on TEST was **`joystick` / `stopwatch`** (`17` errors: `11` joysticks predicted as stopwatches, `6` stopwatches predicted as joysticks). Final TEST comparisons for ResNet and Efficient CNN against `ref_t5` remain `[TBD]`.

---

### 2.2 Section B — VAE vs. VAE-GAN Representation Comparison (Methods, Protocol & Table 2.4)

#### Methods & Protocol (`src/analysis/compare_vae_vaegan.py`)
To evaluate whether adding a Hinge-loss discriminator with Spectral Normalization (`vaegan_adv10_dlr1e4`, warm-started from frozen M1 `vae_z256`) alters what the encoder learns, we compare the frozen M1 VAE (`vae_z256`) and frozen M2 VAE-GAN (`vaegan_adv10_dlr1e4`) under an identical, controlled protocol:

1. **Identical VAL reconstructions (`results/figures/vae_vs_vaegan_reconstructions.png`):** One VAL image per class (`10` images total) is sampled from the class labels with fixed seed `0` (independent of both models) and reconstructed deterministically from each encoder's posterior mean `Dec(mu(x))`. Full-VAL pixel MSE in `[0, 1]` and active latent units (`Var_VAL(mu_j) > 0.01`) are computed on the exact same `1,225` VAL images.
2. **Identical-pair interpolations (`results/figures/vae_vs_vaegan_interpolations.png`):** We reuse the six Milestone 1 class pairs (`DEFAULT_PAIRS`: *Chihuahua↔Japanese spaniel*, *agama↔boa constrictor*, *boa constrictor↔horned viper*, *agama↔Chihuahua*, *joystick↔monitor*, *stopwatch↔bubble*). For each class, the endpoint is the VAL image closest to its class centroid in the M1 VAE latent space; those exact image indices are reused unchanged for the VAE-GAN across `8` linear latent steps.
3. **Controlled linear probe (Table 2.4):** We freeze the VAE-GAN encoder, extract posterior means on un-augmented TRAIN and VAL images, standardize using TRAIN statistics only, and train a linear probe (`probe_linear_vaegan`) reusing the **exact hyperparameters of the selected M1 VAE linear probe** (`results/probe_linear_selected.json`: `probe_linear_t7`, `lr = 1e-3`, `l2 = 1e-3`, `epochs = 200`, `batch_size = 256`, `patience = 15` on `val_loss`, `seed = 42`). No new hyperparameter search is performed, so the encoder representation is the sole variable between the two rows of Table 2.4. Once VAL results are verified, `src.analysis.evaluate_test --final` evaluates `probe_linear_vaegan` once on TEST.
4. **Geometric shift check:** To quantify whether adversarial gradients moved the latent geometry even if probe accuracy stays close, we compute **linear CKA** (Kornblith et al., 2019) between the two encoders' `1,225 × 256` VAL posterior-mean matrices (`1.0` = identical up to rotation and isotropic scaling).

#### Results & Interpretation (Table 2.4)
**Starting from our preregistered prediction (`results/predictions.md`, Hassan, 21 Dec 2026):** Because `vaegan_adv10_dlr1e4` was warm-started from `vae_z256` with unchanged reconstruction and KL (`beta = 1`) terms and the discriminator acts only on decoder outputs, we predicted the VAE-GAN linear probe would stay within `±0.03` VAL macro-F1 of `0.4035` (possibly slightly higher), retain nearly all `256` active units, keep high linear CKA (`> 0.8`), and produce visually sharper reconstructions and interpolations at equal or lower VAL MSE.

Exact numbers from `results/tables/table_2_4_representation.csv` and `results/vae_vs_vaegan_summary.json` (same 1,225 VAL images; figures in `results/figures/vae_vs_vaegan_reconstructions.png` and `results/figures/vae_vs_vaegan_interpolations.png`):

| Encoder | Encoder Run | Probe Run | VAL Acc | VAL Macro-F1 | TEST Acc | TEST Macro-F1 | Active Units | VAL MSE [0,1] |
|---|---|---|---:|---:|---:|---:|---:|---:|
| VAE (Milestone 1) | `vae_z256` | `probe_linear_t7` | 0.4041 | 0.4035 | 0.3880 | 0.3809 | 256 / 256 | 0.01168 |
| VAE-GAN (Milestone 2) | `vaegan_adv10_dlr1e4` | `probe_linear_vaegan` | 0.3910 | 0.3858 | 0.3780 | 0.3690 | 256 / 256 | 0.01140 |

- **Linear CKA (VAL posterior means, VAE vs. VAE-GAN):** **0.9864** (`0.986412`)
- **Interpretation:** Our prediction held on every structural expectation and on the magnitude of the probe shift, though the sign of the probe shift was slightly negative rather than positive:
  1. **Encoder representation barely moved (`CKA = 0.9864`, `256/256` active units):** Warm-starting from `vae_z256` while retaining the full reconstruction + `beta = 1` KL terms preserved all 256 active latent dimensions and kept the VAL latent-mean geometry nearly identical up to rotation/scaling (`linear CKA = 0.9864`, far above our `> 0.8` threshold).
  2. **Linear separability slipped slightly on both VAL and TEST (`-0.0177` VAL F1, `-0.0119` TEST F1):** Under identical probe settings (`probe_linear_t7` config reused unchanged), the VAE-GAN encoder scored `0.3910` VAL accuracy / `0.3858` VAL macro-F1 versus `0.4041` / `0.4035` for the plain VAE (`-0.0131` accuracy, `-0.0177` macro-F1—inside our predicted `±0.03` band). The single final TEST evaluation (`results/test/probe_linear_vaegan_test.json`; confusion matrix `results/figures/probe_linear_vaegan_test_confusion.png`) confirmed the exact same pattern: `probe_linear_vaegan` reached **`0.3780` TEST accuracy and `0.3690` TEST macro-F1** versus **`0.3880` / `0.3809`** for the M1 VAE linear probe (`-0.0100` accuracy, `-0.0119` macro-F1), with **`agama` / `horned viper`** as the most confused pair (`19` errors: `11` agamas predicted as horned vipers, `8` horned vipers predicted as agamas). Adversarial gradients passing back through the decoder did not improve linear class separability; instead, they slightly favored local visual plausibility over linearly separable class boundaries.
  3. **Reconstruction fidelity slightly improved (`0.01168 → 0.01140` VAL MSE, `-2.4%`):** Deterministic posterior-mean reconstructions achieved lower pixel MSE alongside sharper visual detail on the same 10 VAL class exemplars and 6 interpolation pairs, showing that adversarial training primarily benefited the decoder while leaving the encoder's semantic representation largely unchanged.

---

### 2.3 Section C — Table 2.6 Quality-vs-Cost Analysis

Generated from `results/tables/table_2_6_cost.csv` and `results/cost_measurements.json` via `python -m src.evaluation.cost table` (`[TBD]` remains only for the optimiser-study winner's unrecorded inference timing and GPU name):

| Model | From | Selected Run | Params | Train Time | Peak GPU (MB) | ms / image | Kind | Hardware |
|---|---|---|---:|---:|---:|---:|---|---|
| Convolutional VAE (chosen) | M1 | `vae_z256` | 3,926,915‡ | 2.3 min (138.2 s) | 1,678.2 | 0.0620 | generation | Tesla T4 |
| Linear probe (frozen VAE encoder) | M1 | `probe_linear_t7` | 2,570 | 0.3 min (20.4 s) | 28.7 | 0.1649* | inference | Tesla T4 |
| MLP probe (frozen VAE encoder) | M1 | `probe_mlp_t5` | 136,714 | 0.2 min (11.4 s) | 26.0 | 0.2368* | inference | Tesla T4 |
| Fine-tuned VAE encoder | M1 | `finetune_t03_lr1e-3` | 1,439,818 | 3.9 min (236.6 s) | 1,700.2 | 0.0838 | inference | Tesla T4 |
| Supervised baseline | M1 | `supervised_t07_h512` | 1,573,962 | 4.3 min (258.5 s) | 1,697.5 | 0.1214 | inference | Tesla T4 |
| Pretrained reference (upper reference) | M1 | `ref_t5` | 23,608,202 | 8.0 min (477.2 s) | 6,254.2 | 1.2583 | inference | Tesla T4 |
| Residual CNN (ResNet-type, from scratch) | M2 | `resnet_t02_lr1e-3` | 2,802,410 | 11.3 min (676.7 s) | 2,017.1 | 0.5234 | inference | Tesla T4 |
| **Efficient CNN (from scratch)** | **M2** | **`effnet_t08_lr3e-3_nose`** | **476,362** | **10.1 min (608.8 s)** | **1,669.0** | **0.5969** | inference | Tesla T4 |
| Vision Transformer (ViT, from scratch) | M2 | `vit_t04_patch4` | 835,722 | 20.0 min (1,201.4 s) | 3,735.2 | 1.2887 | inference | Tesla T4 |
| Best classifier of the optimiser study | M2 | `opt_efficient_cnn_rmsprop_lr1e-2_s42` | 476,362 | 7.6 min (455.8 s) | 1,363.9 | `[TBD]` | inference | GPU (`[TBD]` name) |
| VAE-GAN (generator + discriminator) | M2 | `vaegan_adv10_dlr1e4` | 6,691,652§ | 21.9 min (1,317.0 s†) | 5,585.3 | 0.0665 | generation | Tesla T4 |
| Linear probe (frozen VAE-GAN encoder) | M2 | `probe_linear_vaegan` | 2,570 | 0.3 min (19.5 s) | 134.0 | 0.3253* | inference | Tesla T4 |

*\*Probe timing and parameter counts cover the probe head only (excluding the one-off frozen encoder pass).*  
*†Includes periodic FID monitoring during training; pure VAE-GAN training time is `975 s` (`16.3 min`), warm-started from `vae_z256` (its 138.2 s training time is not included).*  
*‡VAE breakdown (`results/cost_measurements.json`): encoder `2,486,080` + decoder `1,440,835` = `3,926,915` params.*  
*§VAE-GAN breakdown: generator `3,926,915` + discriminator `2,764,737` = `6,691,652` params (only the generator is used at sampling time). Generation timings use prior `z ~ N(0, I)`, 10,000 samples, batch 256, eager Keras, median of 3 passes after 1 warm-up on Tesla T4.*

#### Quality-vs-Cost Interpretation
- **Efficient CNN sets the quality-vs-cost Pareto frontier among from-scratch classifiers—with a nuance on GPU inference latency:** `effnet_t08_lr3e-3_nose` achieved the highest VAL macro-F1 (`0.7817`) while requiring only **476,362 parameters**—**5.88× fewer** than the Residual CNN (`2,802,410`, `0.7751`), **3.30× fewer** than the M1 supervised baseline (`1,573,962`, `0.6862`), and **1.75× fewer** than ViT (`835,722`, `0.6365`). It also used the lowest peak GPU memory (`1,669.0 MB`) and fastest training time (`608.8 s`, `10.1 min`) among the three Milestone 2 classifiers, and retraining it with the winning optimiser setting (`opt_efficient_cnn_rmsprop_lr1e-2_s42`) cut training time further to `7.6 min` (`455.8 s`) and peak memory to `1,363.9 MB`. Notably, however, **ResNet is slightly faster per image at inference on Tesla T4 (`0.5234 ms/image`, `0.641 s` over VAL) than Efficient CNN (`0.5969 ms/image`, `0.731 s` over VAL)** despite having `~5.9×` more parameters, because dense `3×3` convolutions achieve higher arithmetic intensity on GPU compute units than memory-bandwidth-bound depthwise-separable inverted-residual blocks.
- **Parameter count understates ViT's compute, memory, and latency cost at `patch_size = 4`:** Although `vit_t04_patch4` has 3.35× fewer parameters than ResNet (`835,722` vs. `2,802,410`) and `28.2×` fewer than the pretrained ResNet50 (`23.6M`), halving the patch size from `8` to `4` creates `257` tokens and $O(N^2)$ self-attention activation matrices (`66,049` entries per head per block). Consequently, ViT consumed **3,735.2 MB peak GPU memory** (`2.24×` Efficient CNN, `1.85×` ResNet), **1,201.4 s (`20.0 min`) of training time** (`1.97×` Efficient CNN, `1.78×` ResNet), and **1.579 s over VAL (`1.2887 ms/image` on Tesla T4)**—`2.46×` slower per image than ResNet (`0.5234 ms/image`), `2.16×` slower than Efficient CNN (`0.5969 ms/image`), slightly slower than the 23.6M-parameter pretrained ResNet50 (`1.2583 ms/image`), and **10.6× slower** than the M1 supervised CNN (`0.1214 ms/image`)—while scoring `0.1452` VAL macro-F1 lower than Efficient CNN.
- **Frozen probes vs. end-to-end training:** Both frozen-encoder linear probes (`probe_linear_t7` on VAE and `probe_linear_vaegan` on VAE-GAN) have only `2,570` parameters and train in ~`20 s` (`20.4 s` / `19.5 s`) once latent means are cached, making them cheap diagnostic tools (`0.1649–0.3253 ms/image` probe-only), but their accuracy ceiling (`0.3858–0.4463` VAL macro-F1 including the MLP probe) trails end-to-end classifiers by `> 0.22` macro-F1.
- **Pretrained upper reference (`ref_t5`):** ImageNet-1k ResNet50 reaches `0.9458` TEST macro-F1 at `23.6M` parameters (`49.6×` Efficient CNN), `6,254.2 MB` peak memory, and `1.2583 ms/image` on VAL (`10.4×` slower per image than the M1 supervised CNN), illustrating the resource cost of large pretrained backbones.
- **Adversarial generator overhead is paid at training time, not sampling time (VAE vs. VAE-GAN):** Adding the `2,764,737`-parameter Hinge discriminator raised total training parameters by `1.70×` (`3,926,915 → 6,691,652`), peak GPU memory by `3.33×` (`1,678.2 → 5,585.3 MB`), and pure training time by `7.05×` (`138.2 → 975 s`, `1,317.0 s` with FID monitoring). However, because the discriminator is discarded at sampling time and the decoder architecture is unchanged, per-image generation speed on Tesla T4 is virtually identical: **`0.0620 ms/image`** (VAE) vs. **`0.0665 ms/image`** (VAE-GAN)—roughly `15,000–16,100` generated images per second.
