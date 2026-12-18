# Milestone 2 VAE-GAN Results Classification (All 6 Runs)

**Owner:** Raed Hassan (Member 2, VAE & VAE-GAN)  
**Date:** 19 December 2026  
**Evidence:** All 6 uninterrupted 50-epoch run records in [`results/runs/`](../runs/) and loss figures in [`results/figures/`](../figures/). Every run was warm-started from the frozen Milestone 1 VAE (`vae_z256`, VAL `mse_01 = 0.01309`, `256/256` active units) and trained for 50 epochs on TRAIN/VAL using Hinge loss and Adam (`beta_1 = 0.5`).

> **How to read the bottom-right panel (Discriminator Logit Scores):**  
> In a healthy **Hinge-loss** VAE-GAN, `D(real)` should stay near **`+0.5` to `+1.0`** and `D(fake)` near **`-1.0` to `-0.5`** (around the dotted `±1` margins), while `train d_loss` stays roughly in **`0.6`–`1.2`**. If `d_loss` collapses near `0` and `D(real)` climbs far above `+1`, the Discriminator has overpowered the VAE.

## Summary Tier Table (All 6 Runs — 50/50 Epochs, `resumed = False`)

| Tier | Run | Change from Default | Time (s) | VAL `mse_01` | VAL `d_loss` | `D(real)` / `D(fake)` | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| **Good** | [`vaegan_adv60`](../runs/vaegan_adv60.json) | `adv_weight = 60` | `1007.8` | `0.01310` | `0.839` | `+0.53` / `-1.11` | **Best overall dynamics** — locks into Hinge equilibrium at epoch 8 and holds it smoothly for 42 epochs |
| **Good** | [`vaegan_dlr1e4`](../runs/vaegan_dlr1e4.json) | `disc_lr = 1e-4` (TTUR) | `993.4` | `0.01288` | `0.560` | `+1.00` / `-0.93` | **Cleanest symmetric ending & low MSE** — slower critic caps D drift (`+3.1`) and converges tightly at `±1` |
| **Mid** | [`vaegan_fm10`](../runs/vaegan_fm10.json) | `feat_weight = 10` | `1038.2` | `0.01287` | `1.122` | `+0.81` / `-1.34` | **Solid late recovery** — spent ~28 epochs D-dominated (`+4.3`) before recovering near `±1` |
| **Mid** | [`vaegan_default`](../runs/vaegan_default.json) | Baseline (`adv = 20`) | `944.1` | `0.01288` | `0.223` | `+1.57` / `-1.50` | **Late, fragile recovery** — spent ~35 epochs D-dominated (`+4.65`) and drifted slightly back above `+1` at epoch 50 |
| **Bad** | [`vaegan_adv5`](../runs/vaegan_adv5.json) | `adv_weight = 5` | `1000.7` | `0.01261` | `0.034` | `+5.12` / `-1.65` | **Discriminator dominance** — `adv_weight` too weak, `d_loss` collapses near `0`, acts like plain VAE |
| **Bad** | [`vaegan_nosn`](../runs/vaegan_nosn.json) | Spectral Norm **OFF** | `1042.4` | `0.01290` | `0.014` | `+53.49` / `-3.07` | **Worst / Unbounded explosion** — logits explode to `+53.5`, `d_loss` crashes to `0.001` |

*(All 6 runs kept `256/256` active latent units — zero posterior collapse.)*

---

## 1. GOOD Results

### `vaegan_adv60` — #1 Best Training Dynamics
* **What happens:** During the warm-up ramp (epochs 1–6), `D(real)` briefly rises to `+2.9`. As soon as `adv_weight` reaches `60`, the Decoder pushes back, pulls `D(real)` to `~+0.65` and `D(fake)` to `~-0.85`, and holds that balanced Hinge equilibrium from **epoch 8 through epoch 50**.
* **Why it's Good:** Only run that avoids prolonged early discriminator dominance. `train d_loss` stays healthy (`0.9–1.1`), `train g_adv` steadily improves (`1.15 → 0.85`), and reconstruction stays right at M1's level (`mse_01 = 0.01310`).

![vaegan_adv60 training curves](../figures/vaegan_adv60_losses.png)

### `vaegan_dlr1e4` — #2 Cleanest Final Equilibrium & Low MSE (TTUR)
* **What happens:** Halving the discriminator learning rate (`disc_lr = 1e-4`) caps early `D(real)` around `+3.1` (much lower than `default`'s `+4.65` or `fm10`'s `+4.3`). Around epoch 33–38, the Decoder catches up cleanly and locks right onto the Hinge margins (`VAL D(real) = +1.00`, `D(fake) = -0.93`, `train g_adv` steadily falling to `0.85`).
* **Why it's Good:** Achieves lower pixel MSE (`0.01288`) than M1 (`0.01309`) with smooth, well-controlled late equilibrium.

![vaegan_dlr1e4 training curves](../figures/vaegan_dlr1e4_losses.png)

---

## 2. MID Results

### `vaegan_fm10` — Late Recovery with Feature Matching
* **What happens:** Spends epochs 1–28 in mild discriminator dominance (`train d_loss ≈ 0.12`, `D(real)` peaking at `+4.3`), then recovers around epoch 30 to finish near `D(real) ≈ +1.05` / `D(fake) ≈ -1.05`.
* **Why it's Mid:** Final VAL `mse_01` (`0.01287`) is strong, but it spent over half of training D-dominated and shows noisier `val_d_loss` swings (`0.25–1.35`) with higher `train g_adv` (`~1.15`). Worth visually inspecting alongside `adv60` and `dlr1e4`.

![vaegan_fm10 training curves](../figures/vaegan_fm10_losses.png)

### `vaegan_default` — Stable Baseline, Prolonged Early D-Dominance
* **What happens:** Spends epochs 1–35 in discriminator dominance (`train d_loss ≈ 0.12`, `D(real)` climbing to `+4.65`), briefly recovers around epochs 38–42 (`D(real) ≈ +0.95`), then drifts slightly above margin again (`VAL d_loss = 0.223`, `D(real) = +1.57`, `D(fake) = -1.50`).
* **Why it's Mid:** Completely finite with good pixel MSE (`0.01288`), but `adv_weight = 20` at equal learning rates (`2e-4`) takes much longer to balance than `adv_weight = 60` (`vaegan_adv60`) or slower D (`vaegan_dlr1e4`).

![vaegan_default training curves](../figures/vaegan_default_losses.png)

---

## 3. BAD Results *(Evidence for `vaegan_failures.md` & `failure_cases.png`)*

### `vaegan_adv5` — Discriminator Dominance (Adversarial Weight Too Weak)
* **What happens:** `train d_loss` collapses to **`~0.03`** by epoch 15 and never recovers; `D(real)` climbs monotonically to **`+6.0`** while `train g_adv` worsens steadily (`0.95 → 1.48`).
* **Why it's Bad:** Against the 12,288-pixel sum reconstruction loss (`~620`), `adv_weight = 5` is too small for the Decoder to resist the Critic, so the model falls back to plain blurry pixel minimization (`mse_01 = 0.01261`).

![vaegan_adv5 training curves](../figures/vaegan_adv5_losses.png)

### `vaegan_nosn` — Unbounded Hinge Logit Explosion (No Spectral Norm)
* **What happens:** Removing Spectral Normalization causes `D(real)` to explode to **`+53.5`** (over 50× past the `+1` Hinge margin), `train d_loss` crashes to **`0.001`**, and `train g_adv` balloons to **`2.85`**.
* **Why it's Bad (Worst):** Textbook proof of why Spectral Normalization is mandatory with Hinge loss—without a Lipschitz constraint on the Discriminator, Hinge scores diverge and kill useful adversarial gradients.

![vaegan_nosn training curves](../figures/vaegan_nosn_losses.png)
