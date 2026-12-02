# VAE choice and posterior collapse (Milestone 1, Week 10)

**Author:** Raed Hassan (Member 2, VAE & VAE-GAN)
**Date:** 2 December 2026
**Evidence:** the six run records in `results/runs/`, Table 1.2 (`results/tables/table_1_2_vae_settings.csv`), `results/figures/vae_curves.png`, `results/vae_selected.json`. All numbers below are on VAL.

## 1. Decision

I chose **`vae_z256`**: latent size 256, beta = 1, KL warm-up on for 10 epochs, 50 epochs, seed 42. It is frozen. It is not retrained or replaced in Milestone 2 unless a change is documented in `docs/changes_m2.md`.

## 2. Selection criterion

**Lowest negative ELBO on VAL, computed with beta = 1, at the end of training.**

I fixed this criterion because the negative ELBO (reconstruction error plus KL) is the only quantity that means the same thing for all six runs. The `loss` column does not: it depends on each run's own beta. All six runs share the same data, epoch budget, batch size, learning rate and seed, so the comparison changes one setting at a time.

## 3. Results

| Rank | Run | Latent | Beta | Warm-up | Neg. ELBO | Recon | KL | MSE (0-1) | Active units |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **vae_z256** | 256 | 1 | on | **822.4** | 643.4 | 178.9 | 0.0131 | 256 / 256 |
| 2 | vae_default | 128 | 1 | on | 844.2 | 675.9 | 168.3 | 0.0138 | 128 / 128 |
| 3 | vae_nowarm | 128 | 1 | off | 852.9 | 687.0 | 165.9 | 0.0140 | 128 / 128 |
| 4 | vae_beta0.5 | 128 | 0.5 | on | 874.7 | 640.7 | 234.0 | 0.0130 | 128 / 128 |
| 5 | vae_beta4 | 128 | 4 | on | 949.7 | 879.9 | 69.8 | 0.0179 | 123 / 128 |
| 6 | vae_z64 | 64 | 1 | on | 970.8 | 846.8 | 124.0 | 0.0172 | 64 / 64 |

## 4. Why `vae_z256`

1. **It has the lowest negative ELBO** (822.4 against 844.2 for the default, 2.6% lower), and the lowest reconstruction error among the beta = 1 runs (recon 4.8% lower than the default).
2. **It overfits least.** At the end of training the gap between VAL and training negative ELBO is about 75 for `vae_z256`, against about 100 for the default and about 169 for `vae_z64`. The larger latent did not cause more overfitting in this study.
3. **It costs almost nothing extra.** Training took 138 s against 132 s (+4.9%), and peak GPU memory was 1678 MB against 1664 MB (+14 MB).
4. **It shows no sign of posterior collapse** (section 6).

## 5. Why not the other runs

- **`vae_default` (latent 128)** is a close second and a reasonable fallback. The gap to `vae_z256` is small (2.6%).
- **`vae_nowarm`** is about 1% worse than the default. I treat that as no clear difference.
- **`vae_beta0.5`** reconstructs best in pixel terms, but it was trained on a different objective, so it scores worse on the beta = 1 criterion. This criterion favours beta = 1 runs by construction. If sharper reconstructions mattered more than the ELBO, I would have to weigh it differently, but the project selects the VAE with a stated VAL criterion and I stated this one.
- **`vae_beta4`** has the blurriest reconstructions and the only inactive units.
- **`vae_z64`** is worst. Its VAL negative ELBO was best at about 931 around epoch 20 and then rose to 971 while training kept improving, which is overfitting (see `vae_curves.png`).

## 6. Posterior collapse

Posterior collapse means the encoder's output for some dimension (or for all of them) matches the prior regardless of the image, so that dimension carries no information. I looked at two signals: the number of active units (variance of the posterior mean across VAL images above 0.01) and the KL term.

**What I saw**

- **`vae_beta4` showed partial collapse.** 5 of 128 units were inactive and the KL fell to 69.8, less than half of the default (168.3). A larger beta makes information in the latent expensive, so the model switches some dimensions off. It is partial: 123 units stayed active and the reconstructions were still recognisable, only blurrier.
- **The other five runs showed no collapse.** Every unit was active in all of them: 64/64, 128/128, 256/256, and the beta = 0.5 and no-warm-up runs at 128/128.
- **No run showed full collapse.** KL never went near zero in any run.
- **KL warm-up was not needed to avoid collapse here.** Without warm-up, the KL started at 44 in epoch 1, against 146 with warm-up, because beta starts at 1. It then climbed steadily to 166 and ended close to the default (168). The decoder did not learn to ignore the latent.
- **During warm-up the KL peaked in epoch 2 and then fell** (default: 201 in epoch 2 to 152 by epoch 12). That is the model adjusting as beta rises to 1, not collapse.

**What the selected VAE (`vae_z256`) shows**

All 256 units are active and the KL is 178.9. But the KL grew only 6% when the latent doubled from 128 to 256 (168.3 to 178.9), so the average information per dimension fell from about 1.31 nats to about 0.70. This suggests the extra dimensions carry little information each, even though all of them pass the activity test.

## 7. Comparison with my predictions (`results/predictions.md`)

| Prediction | Result |
|---|---|
| z64: about the same as the default | **Wrong.** The negative ELBO was 15% worse. I had expected unused dimensions to make the smaller latent harmless, but all dimensions were active, so the model used the capacity it had. |
| z256: about the same | **Roughly right.** A small gain (2.6%). |
| beta 0.5: better reconstruction, higher KL, more active units | **Mostly right.** Recon 5% lower and KL 39% higher. "More active units" could not be confirmed, because all 128 units were already active in the default. |
| beta 4: worse reconstruction, much lower KL, fewer active units | **Right on all three.** |
| No warm-up: about the same | **Right.** About 1% difference. |

## 8. Limitations

- **One seed per run.** I did not measure seed-to-seed variation. Large gaps (z64, beta 4, beta 0.5) are probably real. The 2.6% gap between `vae_z256` and `vae_default` is small, and a second seed could narrow or close it. For reference, in the last 10 epochs the VAL negative ELBO moved by only about 4 to 6 points around its mean in each run, much less than the 22-point gap, but that is epoch-to-epoch noise within one seed, not seed-to-seed noise.
- **The activity test is loose.** A unit counts as active if the variance of its posterior mean exceeds 0.01. It says a dimension varies across images, not how much information it carries. "All 256 units active" therefore does not prove that every unit is useful. A per-unit KL analysis on the frozen VAE would test this, and I have not done it.
- **Final-epoch numbers carry sampling noise.** The VAE samples a random z when it evaluates, so the reconstruction term varies slightly between evaluations. The values here are the ones stored in the run records.
- **The criterion is about the ELBO, not about image quality.** A different criterion, for example perceptual sharpness, could pick a different run.

## 9. Consequences for the project

- Members 3 and 4 must build the encoder with `latent_dim = 256` before loading the encoder weights. A default of 128 will fail to load.
- Checkpoint locations and hashes are in `results/checkpoints.csv`, and `scripts/eval_checkpoint.py` reproduces the VAL numbers from a registered checkpoint.
- The VAE-GAN in Milestone 2 will start from this encoder and decoder.
