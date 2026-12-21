# Member 3 — Milestone 2: VAE vs. VAE-GAN (Table 2.4) and cost (Table 2.6)

Author: Hassan (Member 3). Scripts:

| Script | What it produces | Needs |
|---|---|---|
| `src/analysis/compare_vae_vaegan.py figures` | `results/figures/vae_vs_vaegan_reconstructions.png`, `results/figures/vae_vs_vaegan_interpolations.png`, `results/vae_vs_vaegan_summary.json` (VAL MSE in [0,1], active units, linear CKA) | TF + both checkpoints (Colab) |
| `src/analysis/compare_vae_vaegan.py probe` | `results/runs/probe_linear_vaegan.json`, `results/probe_linear_vaegan_selected.json` | TF + VAE-GAN checkpoint (Colab) |
| `src/analysis/evaluate_test.py --final` | `results/test/probe_linear_vaegan_test.json` + TEST confusion matrix | run **once**, after the probe |
| `src/analysis/compare_vae_vaegan.py table` | `results/tables/table_2_4_representation.csv/.md` | pure Python |
| `src/evaluation/cost.py measure` | `results/cost_measurements.json` (VAE / VAE-GAN parameters and generation time per image) | TF + both checkpoints (Colab) |
| `src/evaluation/cost.py table` | `results/tables/table_2_6_cost.csv/.md` | pure Python |

## Design choices

* **Same images for both models.** Reconstructions use one VAL image per class picked from the labels with a
  fixed seed (no model involved). Interpolation pairs use the class pairs of the Milestone 1 figure
  (`DEFAULT_PAIRS`); the image of each class is the most typical one in the *VAE* latent space (same rule as
  Milestone 1), and those exact indices are reused for the VAE-GAN. Both use the posterior mean.
* **Fair probe comparison.** The VAE-GAN probe is not tuned again: it reuses the settings of the selected VAE
  probe (`results/probe_linear_selected.json`, chosen on VAL in Milestone 1), the same seed (42), epochs (200),
  early stopping (patience 15 on VAL loss) and TRAIN standardisation. Only the encoder changes, so the
  difference in Table 2.4 is caused by the encoder. It is not a new hyper-parameter trial.
* **Did adversarial training change the representation?** Three pieces of evidence: probe accuracy (Table 2.4),
  number of active units, and the linear CKA (Kornblith et al., 2019) between the VAL means of the two encoders
  (1 = same geometry up to rotation and scale).
* **Cost table.** One row per model = its selected run (chosen on VAL by the model's owner). Classifier time per
  image = VAL forward pass / number of VAL images; generator time per image = decoder time per prior sample
  (10,000 samples, batch 256, median of 3 passes after a warm-up). Empty cells mean the record does not contain
  the number; the script prints a warning for each one.

## Colab steps (T4)

Run these as notebook cells (`!` = shell; `$CK` expands the Python variable).

```python
# 0) repo + data (copy the array to the session, never read single images from Drive)
from google.colab import drive; drive.mount('/content/drive')
!git clone <repo>
%cd Computational-Intelligence-Project-Team-11
!git checkout Milestone2 && git pull
!mkdir -p data/processed data/splits checkpoints
!cp "/content/drive/MyDrive/CI images/subset_64.npz" data/processed/
!cp "/content/drive/MyDrive/CI images/"*_indices.csv data/splits/
CK="/content/drive/MyDrive/CI Project Checkpoints/checkpoints"

# 1) dry run (plain VAE used twice: rows must be identical)
!python -m src.analysis.compare_vae_vaegan figures --vae_weights "$CK/vae_z256.weights.h5" --dry_run

# 2) real comparison figures
!python -m src.analysis.compare_vae_vaegan figures --vae_weights "$CK/vae_z256.weights.h5" \
    --vaegan_weights "$CK/vaegan_adv10_dlr1e4.weights.h5"

# 3) linear probe on the VAE-GAN encoder (VAL only)
!python -m src.analysis.compare_vae_vaegan probe --vaegan_weights "$CK/vaegan_adv10_dlr1e4.weights.h5"

# 4) TEST, ONCE (only after steps 2-3 are final)
!python -m src.analysis.evaluate_test --final --test_csv data/splits/test_indices.csv \
    --weights "$CK/vaegan_adv10_dlr1e4.weights.h5" --latent_dim 256 \
    --selected results/probe_linear_vaegan_selected.json

# 5) cost measurements for the generators + ViT inference time
!python -m src.evaluation.cost measure --vae_weights "$CK/vae_z256.weights.h5" \
    --vaegan_weights "$CK/vaegan_adv10_dlr1e4.weights.h5"
!python -m src.experiments.eval_vit --run-id vit_t04_patch4 --runs-dir results/runs --measure-inference

# 6) tables
!python -m src.analysis.compare_vae_vaegan table
!python -m src.evaluation.cost table
```

Copy the probe weights `checkpoints/probe_linear_vaegan.weights.h5` to Drive and add it with its SHA-256 to
`results/checkpoints.csv` (`sha256sum checkpoints/probe_linear_vaegan.weights.h5`).
