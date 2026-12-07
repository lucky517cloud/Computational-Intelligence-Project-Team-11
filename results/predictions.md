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
