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
