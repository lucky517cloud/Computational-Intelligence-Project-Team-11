# CSE473 — Computational Intelligence

## Learning ImageNet Representations with Variational Autoencoders and GANs

**Institution:** Ain Shams University, Faculty of Engineering, Mechatronics Engineering Department
**Course:** CSE473 Computational Intelligence, Fall 2026
**Team:** T42 (5 members)

This repository holds the team's code, experiments, results and documentation. The project learns image representations without labels using a convolutional Variational Autoencoder (VAE), tests the encoder for classification, compares advanced classifiers and optimisers, builds a VAE-GAN, and checks whether generated images help classification.

> Status: working baseline. Commands in section 12 are filled in as each module is finished. Do not add a command here until it has been run successfully.

---

## Table of Contents

1. [Project overview](#1-project-overview)
2. [Dataset and evaluation protocol](#2-dataset-and-evaluation-protocol)
3. [Development environment and data contract](#3-development-environment-and-data-contract)
4. [Repository structure](#4-repository-structure)
5. [Module guide](#5-module-guide)
6. [Team roles and ownership](#6-team-roles-and-ownership)
7. [Milestone 1: encoder and classification](#7-milestone-1-encoder-and-classification)
8. [Milestone 2: classifiers, generation and GANs](#8-milestone-2-classifiers-generation-and-gans)
9. [Timeline](#9-timeline)
10. [Experiments, run records and reproducibility](#10-experiments-run-records-and-reproducibility)
11. [Git rules and team workflow](#11-git-rules-and-team-workflow)
12. [Running the project](#12-running-the-project)
13. [Important project rules](#13-important-project-rules)

---

## 1. Project overview

**Milestone 1: encoder and classification**
1. Build a reproducible 64×64 subset of ImageNet with the team's ten classes.
2. Train a convolutional VAE from scratch on all TRAIN images.
3. Analyse the latent space (projections, traversals, interpolations).
4. Use the encoder for classification: frozen linear and MLP probes, and a fine-tuned encoder.
5. Compare with a supervised baseline and a pretrained reference.
6. Study label efficiency with 10% of the labels.

**Milestone 2: classifiers, generation and GANs**
1. Train three advanced classifiers from scratch (ResNet-type, efficient CNN, ViT) and pick the best by VAL macro-F1.
2. Compare five optimisers on the best classifier.
3. Generate images with the VAE decoder and evaluate with FID/KID.
4. Extend the VAE into a VAE-GAN.
5. Compare VAE and VAE-GAN representations and samples.
6. Test whether class-conditional VAE-GAN images improve classification.

The dataset and splits stay the same in both milestones. The selected Milestone 1 VAE is reused in Milestone 2 unless a change is justified and documented in `docs/changes_m2.md`.

---

## 2. Dataset and evaluation protocol

### 2.1 Classes

| Label | WordNet ID | Class |
|---|---|---|
| 0 | n01687978 | agama |
| 1 | n01742172 | boa constrictor |
| 2 | n01753488 | horned viper |
| 3 | n02085620 | Chihuahua |
| 4 | n02085782 | Japanese spaniel |
| 5 | n03602883 | joystick |
| 6 | n03782006 | monitor |
| 7 | n04044716 | radio telescope |
| 8 | n04328186 | stopwatch |
| 9 | n09229709 | bubble |

These label numbers are used for every model, table and confusion matrix.

### 2.2 Splits

| Split | Comes from | Size | Use |
|---|---|---|---|
| TRAIN | The ten training folders, minus VAL | About 11,700 | Fitting models |
| VAL | Stratified 10% of each class's training images | About 1,300 | Every choice: settings, early stopping, model selection |
| TEST | The official ILSVRC-2012 validation images of the ten classes | 500 (50 per class) | Final evaluation only |

Split index files are saved once in `data/splits/` and reused in both milestones. A fixed-seed, class-stratified 10% labelled subset of TRAIN is also saved as an index file and reused for every 10%-label experiment. The VAE is always trained on all TRAIN images.

Raw and processed images are never committed or redistributed. Every member must accept the ImageNet terms of access.

### 2.3 Evaluation discipline

- Fit everything (normalisation, models, probes) on TRAIN.
- Make every choice on VAL.
- Evaluate each final model once on TEST. Never use TEST, or anything generated from it, for a decision.
- The pretrained reference is an upper reference only and is compared on TEST only.

---

## 3. Development environment and data contract

Taken from the Interface Control Document (ICD). Items marked TBD in the ICD are not fixed yet.

| Item | Value |
|---|---|
| Language | Python |
| Framework | TensorFlow |
| Environment | Google Colab (free tier, one T4 GPU) |
| Dataset format | NumPy NPZ, one file |
| Images | RGB, 64×64, preprocessed with aspect-ratio-preserving resize and centre crop |
| Tensor layout | NHWC, shape `(N, 64, 64, 3)` |
| Pixel range | [-1, 1] |
| Labels | Integers 0–9 as in section 2.1 |
| Module communication | Configuration files (YAML) |
| Python / TensorFlow versions | TBD |

The NPZ file holds `images`, `labels`, WordNet IDs and original `filenames`, all with consistent indexing. The data loader reads the array and the index files and must never let TEST data enter training.

**Interfaces to agree before parallel work:** dataset array format, VAE encoder outputs (latent mean and log-variance), decoder input/output, classifier input and logits output, configuration schema, checkpoint contents and naming, and the JSON run-record schema.

---

## 4. Repository structure

```text
CI_Project/
│
├── README.md
├── .gitignore
│
├── configs/
│   ├── dataset.yaml
│   ├── vae.yaml
│   ├── vae_gan.yaml
│   ├── classifiers/
│   └── optimizers/
│
├── data/
│   ├── raw/                 # Not committed
│   ├── processed/           # Not committed (large files stay in cloud storage)
│   └── splits/              # Split and label-subset index files
│
├── src/
│   ├── data/
│   │   ├── build_subset.py
│   │   ├── dataset.py
│   │   └── transforms.py
│   │
│   ├── models/
│   │   ├── vae/
│   │   │   ├── encoder.py
│   │   │   ├── decoder.py
│   │   │   └── vae.py
│   │   │
│   │   ├── vae_gan/
│   │   │   ├── discriminator.py
│   │   │   └── vae_gan.py
│   │   │
│   │   └── classifiers/
│   │       ├── encoder_classifier.py
│   │       ├── resnet.py
│   │       ├── efficient_cnn.py
│   │       └── vit.py
│   │
│   ├── training/
│   │   ├── trainer.py
│   │   ├── losses.py
│   │   ├── optimizers.py
│   │   ├── scheduler.py
│   │   └── checkpoint.py
│   │
│   ├── generation/
│   │   ├── sampling.py
│   │   └── conditional_generation.py
│   │
│   ├── analysis/
│   │   ├── latent.py
│   │   ├── probes.py
│   │   └── compare_models.py
│   │
│   ├── evaluation/
│   │   ├── classification.py
│   │   ├── fid_kid.py
│   │   └── cost.py
│   │
│   └── experiments/
│       ├── run_vae.py
│       ├── run_classifiers.py
│       ├── run_optimizers.py
│       └── run_augmentation.py
│
├── results/
│   ├── runs/                # One JSON record per training run
│   ├── figures/
│   └── tables/              # Generated from run records
│
├── checkpoints/             # Weights live in cloud storage, never committed
├── tests/
└── docs/
```

Two files named in the team rules are not in this tree yet: `results/predictions.md` (predictions committed before each main study) and `results/checkpoints.csv` (checkpoint locations with SHA-256 hashes). They live in `results/` and are created by their owners. The scripts for table generation, the git contribution report and checkpoint evaluation also have no folder assigned yet; agree on a location (for example `src/evaluation/` or a `scripts/` folder) and update this section.

Large datasets, images and model checkpoints stay out of Git (`.gitignore`) and are linked from cloud storage.

---

## 5. Module guide

| Path | Purpose |
|---|---|
| `configs/` | YAML settings for dataset, VAE, VAE-GAN, classifiers and optimisers. Every run keeps its effective configuration. |
| `data/splits/` | TRAIN / VAL / TEST index files and the fixed 10% labelled-subset index. |
| `src/data/build_subset.py` | Builds the subset from raw ImageNet files; must reproduce the dataset exactly and record converted or rejected files. |
| `src/data/dataset.py` | Loads `dataset.npz` and split indices; blocks TEST from training. |
| `src/data/transforms.py` | Preprocessing and augmentation shared by all classifiers. |
| `src/models/vae/encoder.py` | Encoder: image → latent mean and log-variance. Reused by latent analysis, probes and fine-tuning. |
| `src/models/vae/decoder.py` | Decoder: latent vector → 64×64×3 image (`tanh` output for the [-1, 1] range). |
| `src/models/vae/vae.py` | Combines encoder and decoder, reparameterisation, and the VAE loss. |
| `src/models/vae_gan/discriminator.py` | Discriminator trained from scratch. |
| `src/models/vae_gan/vae_gan.py` | VAE-GAN: encoder, decoder, discriminator and the joint loss. No pretrained network in any loss. |
| `src/models/classifiers/encoder_classifier.py` | VAE encoder plus classification head (fine-tuned) and the supervised baseline. |
| `src/models/classifiers/resnet.py` | ResNet-type classifier. |
| `src/models/classifiers/efficient_cnn.py` | EfficientNet/MobileNet-type classifier. |
| `src/models/classifiers/vit.py` | Vision Transformer adapted to 64×64 images. |
| `src/training/trainer.py` | Shared training loop: augmentation, step budget, early stopping, metrics, trial logging, run records. |
| `src/training/losses.py` | Loss functions. |
| `src/training/optimizers.py` | Optimiser setup, including the custom AdamW tested against the library version. |
| `src/training/scheduler.py` | Learning-rate schedules. |
| `src/training/checkpoint.py` | Save and resume (weights, optimiser and scheduler state, epoch, step). |
| `src/generation/sampling.py` | Prior samples from the VAE and VAE-GAN. |
| `src/generation/conditional_generation.py` | Class-conditional generation and synthetic sets for augmentation. |
| `src/analysis/latent.py` | t-SNE/UMAP, traversals, interpolations, class overlap. |
| `src/analysis/probes.py` | Linear and one-hidden-layer MLP probes on frozen latent means. |
| `src/analysis/compare_models.py` | VAE versus VAE-GAN comparison. |
| `src/evaluation/classification.py` | Accuracy, macro-F1, confusion matrices. |
| `src/evaluation/fid_kid.py` | FID/KID pipeline and classifier agreement. |
| `src/evaluation/cost.py` | Parameters, training time, inference time, peak GPU memory. |
| `src/experiments/` | Entry points that run each study: `run_vae.py`, `run_classifiers.py`, `run_optimizers.py`, `run_augmentation.py`. |
| `results/` | Run records, figures and generated tables. |
| `tests/` | Tests for each module. |
| `docs/` | Design notes, framework guide, `changes_m2.md`. |

---

## 6. Team roles and ownership

Each member owns their code, experiments, figures, and the Methods, Architectures and Results text for their work. Roles run through both milestones.

| Member | Name | Technical role | Main code areas |
|---|---|---|---|
| 1 | | Data & Generation | `src/data/`, `src/generation/`, `src/evaluation/fid_kid.py`, custom AdamW |
| 2 | | VAE & VAE-GAN | `src/models/vae/`, `src/models/vae_gan/` |
| 3 | | Latent Analysis & Comparison | `src/analysis/`, `src/models/classifiers/vit.py`, `src/evaluation/cost.py` |
| 4 | | Fine-tuning & Augmentation | `src/models/classifiers/encoder_classifier.py`, `efficient_cnn.py`, augmentation mixing |
| 5 | | Training Framework & Optimisers | `src/training/`, `src/models/classifiers/resnet.py`, `src/experiments/run_optimizers.py` |

**Management duties** (separate from technical work):

| Duty | Covers |
|---|---|
| Team leader | Weekly agenda, task board, deadlines, blockers, interface agreement, teaching-team contact, repository admin. Coordinates only; does not take ownership of any technical area. |
| Compute scheduler | Spreads runs across members' Colab accounts and tracks GPU load. |
| Oral readiness lead | Code walkthroughs, mock orals, second-reader pairing, reproducibility checks. |
| Protocol checker | TEST discipline, 8-trial limit, committed predictions, consistent training rules, run records. |
| Report editor | Assembles PDFs, checks tables, figures, citations and the AI-tool disclosure. |

**Second-reader pairing:** 1 reviews 2, 2 reviews 3, 3 reviews 4, 4 reviews 5, 5 reviews 1.

Every member must be able to explain and modify any part of the code, interpret the team's results and walk through their own commits in the oral.

---

## 7. Milestone 1: encoder and classification

### 7.1 Convolutional VAE

Built from scratch (no pretrained weights, no ready-made VAE classes). The encoder outputs a mean and log-variance per latent dimension; the reparameterisation trick samples a latent vector; the decoder rebuilds the image.

Loss: `L = L_reconstruction + β · KL(q(z|x) ‖ p(z))`. The report states the likelihood, the scaling of both terms and the justification.

### 7.2 Six-run VAE settings study

From a justified default, change one setting at a time: two other latent sizes, two other β values (β = 1 among the three), and KL warm-up on or off. Six runs, same epoch budget. For each run report on VAL: reconstruction error, KL, negative ELBO (β = 1), active units (variance of posterior mean across VAL > 0.01), training time and peak GPU memory. Select the VAE with a stated VAL criterion and freeze it.

### 7.3 Latent analysis

t-SNE/UMAP of VAL latent means coloured by class, traversals of active dimensions, interpolation between two classes, and discussion of overlapping classes.

### 7.4 Classification with the encoder

1. Frozen linear probe on latent means.
2. Frozen MLP probe (one hidden layer) on latent means.
3. Fine-tuned encoder with a classification head.
4. Supervised baseline: same architecture, random initialisation.
5. Pretrained reference (e.g. ResNet-18), TEST comparison only.

Probes use the latent mean rather than a sampled vector; the report explains why.

### 7.5 Label efficiency

Linear probe, fine-tuned encoder and supervised baseline at 10% of the labels, same fixed subset, three seeds, mean and standard deviation reported.

### 7.6 Required results

| Table | Content |
|---|---|
| 1.1 | Dataset: classes, splits, counts, converted/rejected files |
| 1.2 | VAE settings: six runs |
| 1.3 | Classifiers: probes, fine-tuned, supervised, pretrained reference |
| 1.4 | Label efficiency at 10% versus 100% |

Figures: example images, VAE curves, VAL reconstructions, latent projections, traversals, interpolations, TEST confusion matrix of the best eligible classifier.

---

## 8. Milestone 2: classifiers, generation and GANs

### 8.1 Advanced classifiers

ResNet-type, efficient CNN and ViT, all from random initialisation with the same augmentation, step budget and early-stopping rule. At most 8 trials per model. The best is selected by VAL macro-F1.

### 8.2 Optimiser study

Best classifier retrained with SGD (Nesterov), RMSprop, Adam, AdamW and NAdam. Per optimiser: five learning rates on a log scale, then two other values of one key setting (momentum, β₂ or weight decay) at the best learning rate: 7 runs each, 35 in total. The best setting per optimiser gets two more seeds. One custom optimiser update rule (e.g. AdamW) is shown to match the library version. The best result is evaluated once on TEST.

### 8.3 Generation

At least 64 prior samples, class-conditional samples for every class (conditional VAE or a distribution fitted to each class's latent means; choose one and justify), FID/KID against TRAIN with 10,000 generated images per model, and classifier agreement using the best classifier. VAL is not used for FID/KID.

### 8.4 VAE-GAN

Discriminator trained from scratch; encoder, decoder and discriminator trained together. State every loss term and weight. No pretrained network in any loss. Document stability methods and every failure, with run records preserved. Compare VAE and VAE-GAN on reconstructions, samples, FID, KID and linear-probe accuracy.

### 8.5 Generated images as training data

Class-conditional VAE-GAN samples added to TRAIN in equal numbers per class at ratios 0, 0.25, 0.5 and 1 generated images per labelled real image, for the best classifier and the fine-tuned encoder, at 10% and 100% labels. At 10% labels, anything in the generation pipeline that needs labels may use only the labelled 10% of TRAIN. Report whether generated images help, hurt or make no difference; a negative result is acceptable.

### 8.6 Required results

| Table | Content |
|---|---|
| 2.1 | Advanced classifiers, Milestone 1 classifiers, pretrained reference |
| 2.2 | Optimisers: learning-rate and key-setting comparisons, three-seed results |
| 2.3 | Generation: FID, KID, classifier agreement, reconstruction MSE |
| 2.4 | Linear probes on VAE and VAE-GAN encoders |
| 2.5 | Augmentation at 10% and 100% labels |
| 2.6 | Cost: parameters, training time, GPU memory, per-image time, hardware |

Figures: classifier curves, optimiser learning-rate curves, sample grids, reconstruction and interpolation comparisons, loss curves, FID during VAE-GAN training, accuracy versus synthetic ratio, failure cases.

---

## 9. Timeline

The plan assumes Milestone 1 is due at the end of week 12 and Milestone 2 at the end of week 16. If the official dates differ, shift the weeks. The team finishes each milestone one week early; weeks 12 and 16 are buffers.

| Week | Focus | Key deadlines |
|---|---|---|
| 9 | Foundations (M1) | Tue: dataset array and split files. Wed: framework v0 merged. Thu: six VAE runs launched. |
| 10 | VAE choice and encoder classifiers | Mon: six VAE runs done. Tue: VAE chosen and frozen, framework v1. Wed: table script. Thu: Table 1.2. |
| 11 | Label efficiency, TEST, M1 finished | Mon: M1 settings frozen. Tue: label-efficiency runs done. Wed: TEST once per final model. Thu: tables and report sections. Fri: M1 ready. |
| 12 | M2 begins; M1 buffer | Thu: ViT, efficient CNN and ResNet trials done. Fri: best classifier announced. |
| 13 | Optimiser sweep, VAE-GAN refinement | Mon: sweep run list handed out. Tue: FID monitor ready. Thu: sweep runs done. Fri: VAE-GAN frozen, 35 runs collected. |
| 14 | Seeds, synthetic data, augmentation starts | Mon: VAE-GAN checkpoint confirmed. Tue: synthetic sets ready, optimiser seeds done. Wed: best classifier chosen, TEST. Thu: Table 2.2, classifier agreement. |
| 15 | M2 finished | Tue: augmentation runs done. Wed: Tables 2.3, 2.5, 2.6. Thu: tables regenerated, report sections. Fri: M2 ready. |
| 16 | Buffer only | Report polish, oral preparation, fixes. No new experiments. |

**Critical dependency chains**

```text
Week 9:  M1 dataset (Tue) -> M5 smoke test, M2 real-data VAE run (Wed), M4 trials (Thu)
Week 10: M2 frozen VAE (Tue) -> M3 latent analysis, M4 fine-tuning
Week 11: M3 probe settings (Mon) -> M4 label efficiency (Tue) -> TEST (Wed) -> M3 Table 1.3 (Thu)
Week 12: M3 + M4 trials (Thu) -> M5 best-classifier decision (Fri)
Week 13: M5 run list (Mon) -> everyone's sweep runs (Thu) -> M5 collection (Fri)
Week 14: M2 VAE-GAN checkpoint (Mon) -> M1 synthetic sets (Tue) -> M4 augmentation (Wed on)
         M5 best classifier (Wed) -> M1 agreement, M4 runs
Week 15: M1 + M2 + M4 outputs (Tue) -> M3 Table 2.6 (Wed) -> M5 regeneration (Thu)
```

If a producer misses its due day, raise it at the Wednesday gate check. The consumer keeps working on a placeholder (random tensors, the previous checkpoint or a dummy sample set) until the real output arrives.

---

## 10. Experiments, run records and reproducibility

### 10.1 Run records

Every training run, including failed and abandoned ones, writes one JSON file to `results/runs/` with: the member who ran it, git commit hash, full configuration and seed, GPU, training time, peak GPU memory, final metrics, and enough information to identify the model, study and run. A resumed run updates the same file and accumulates its training time.

### 10.2 Predictions

Before each main study the study owner commits `results/predictions.md` with what they expect and why, with their name. Studies: VAE settings, label efficiency, the three advanced classifiers, the optimiser study, VAE versus VAE-GAN, generated images as training data. A wrong prediction is fine.

### 10.3 Tables and checkpoints

- Generate every table from the run records into `results/tables/`, never by hand.
- Keep the weights of every model in the tables in cloud storage and list them with SHA-256 hashes in `results/checkpoints.csv`.
- Provide one script that evaluates a listed checkpoint on VAL or TEST.
- Provide a way to reproduce at least one table from the committed run records.
- Running the subset builder on the raw data must reproduce the dataset exactly.

### 10.4 Controlled comparisons

- Same augmentation, same early-stopping rule on VAL and same maximum number of training **steps** (not epochs) for every classifier.
- At most 8 hyperparameter trials per model, all at 100% labels, every trial reported. Chosen settings are reused unchanged at 10% labels and at every synthetic ratio. Optimiser-study runs do not count towards the limit.
- Every 10%-label run uses three seeds on the same labelled subset; a difference is real only if it is larger than the spread between seeds.

### 10.5 Compute and checkpointing

- Designed for the free Colab tier (one T4); spread GPU-heavy runs across members' accounts and record who ran what.
- Save checkpoints (weights, optimiser and scheduler state, epoch, step) to Google Drive regularly; every training script must resume from its latest checkpoint.
- Store the dataset as one array file, copy it into the session and load it into memory.
- If time runs short, cut in this order: fewer trials per model (still log each), smaller step budgets (same for every model), fewer seeds at 100% labels. Never cut split discipline, run records or honest reporting.

---

## 11. Git rules and team workflow

- One private GitHub repository, private until marks are published.
- Each member commits from their own account with a consistent name and email, with descriptive messages, steadily every week.
- Never force-push. Merge pull requests with **Create a merge commit** (no squash, no rebase). Do not delete a branch before it is merged.
- Never commit images, data or checkpoints.
- Tag the submitted commits `m1-final` and `m2-final`.
- Cite public code and sources, adapt rather than copy, and disclose AI tools used. Code sharing between teams is not allowed.
- Each milestone report includes a contribution table and weekly commit chart generated from the git history, with the script that produced them.

**Weekly rhythm:** Monday sync, Wednesday gate check, Friday delivery check. Every task has an owner and a due day, and a producer's day is always earlier than its consumer's.

**Reports:** each milestone is submitted as a PDF with sections for summary, data and splits, methods, architectures, protocol, results, discussion, contribution report and AI-tool disclosure.

---

## 12. Running the project

Commands depend on the final entry points and environment. Each module owner documents theirs in `docs/` or next to their code. At minimum the repository will provide documented commands to:

1. Rebuild the dataset subset from the permitted raw ImageNet source.
2. Verify the split and index files.
3. Run the tests.
4. Launch and resume a training run from a configuration.
5. Evaluate a registered checkpoint on VAL or TEST.
6. Generate tables from run records and reproduce at least one reported table.
7. Generate the required figures and the contribution report.

### 12.1 Member 3 (Latent Analysis, ViT, Tables 2.1 / 2.4 / 2.6, Git Report)

Run from the repository root (Colab T4 for TensorFlow commands; pure Python locally for table/report builders):

```bash
# ViT trials (Milestone 2, Table 2.1 — Colab T4, TRAIN/VAL only; supports --trial <id> or --all)
python -m src.experiments.run_vit_trials --all --resume \
    --npz-path data/processed/subset_64.npz \
    --splits-dir data/splits \
    --checkpoint-root "/content/drive/MyDrive/CI Project Checkpoints/checkpoints/m2_vit"

# ViT architecture diagram -> results/figures/arch_vit.png
python scripts/arch_vit.py

# Table 2.1 (advanced classifiers + M1 classifiers + pretrained reference) & classifier curves
python -m src.analysis.compare_models

# VAE vs. VAE-GAN comparison figures (pass --dry_run to verify with the plain VAE twice)
python -m src.analysis.compare_vae_vaegan figures \
    --vae_weights "<drive>/vae_z256.weights.h5" \
    --vaegan_weights "<drive>/vaegan_adv10_dlr1e4.weights.h5"

# Linear probe on frozen VAE-GAN encoder (reuses probe_linear_t7 settings; VAL only)
python -m src.analysis.compare_vae_vaegan probe \
    --vaegan_weights "<drive>/vaegan_adv10_dlr1e4.weights.h5"

# Table 2.4 (VAE vs. VAE-GAN representation table) -> results/tables/table_2_4_representation.{csv,md}
python -m src.analysis.compare_vae_vaegan table

# Table 2.6 cost measurements (Colab T4: VAE/VAE-GAN params & generation ms/img) and table builder
python -m src.evaluation.cost measure \
    --vae_weights "<drive>/vae_z256.weights.h5" \
    --vaegan_weights "<drive>/vaegan_adv10_dlr1e4.weights.h5"
python -m src.evaluation.cost table

# Git contribution table and weekly commit chart (pass --branch Milestone2 to scope to one branch)
python -m src.tools.git_report --branch Milestone2

# Member 3 unit tests (pure Python, no TensorFlow required)
python -m pytest tests/test_compare_models.py tests/test_compare_vae_vaegan.py tests/test_cost.py -v
```

See `results/docs/member3_m2_comparison_and_cost.md` and `results/docs/member3_m2_vit_and_report_draft.md` for full Colab walkthroughs and design notes.

Environment setup (Python and TensorFlow versions): TBD.

---

## 13. Important project rules

1. Never use TEST to select or tune a model.
2. Keep the same dataset and splits across both milestones.
3. Train the VAE on all TRAIN images.
4. Same augmentation, early stopping and step budget for fair classifier comparisons.
5. At most 8 hyperparameter trials per model, except the optimiser study.
6. Use the same fixed 10%-label subset and three seeds for 10%-label experiments.
7. No pretrained weights in the VAE, the Milestone 2 classifiers or any VAE-GAN loss.
8. Keep raw images, processed data and checkpoints out of Git.
9. Record every run, including failures.
10. Generate tables from run records, not by hand.
11. Report negative results and failures honestly.
12. Keep individual contributions visible and reproducible.
