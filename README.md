# CSE473 --- Computational Intelligence

## Learning ImageNet Representations with Variational Autoencoders and GANs

**Institution:** Ain Shams University --- Faculty of Engineering,
Mechatronics Engineering Department\
**Course:** CSE473: Computational Intelligence\
**Semester:** Fall 2026\
**Team size:** 5 members

This repository contains the team's implementation, experiments,
analysis, and reports for the project. The project learns image
representations without labels using a convolutional Variational
Autoencoder (VAE), evaluates the learned encoder for classification,
compares advanced classifiers and optimizers, develops a VAE-GAN, and
investigates whether generated images improve classification.

------------------------------------------------------------------------

## Table of Contents

-   [1. Project Overview](#1-project-overview)
-   [2. Project Objectives](#2-project-objectives)
-   [3. Dataset and Evaluation
    Protocol](#3-dataset-and-evaluation-protocol)
-   [4. System Architecture](#4-system-architecture)
-   [5. Team Roles and
    Responsibilities](#5-team-roles-and-responsibilities)
-   [6. Milestone 1 --- Encoder and
    Classification](#6-milestone-1--encoder-and-classification)
-   [7. Milestone 2 --- Classifiers, Generation, and
    GANs](#7-milestone-2--classifiers-generation-and-gans)
-   [8. Project Timeline](#8-project-timeline)
-   [9. Repository Structure](#9-repository-structure)
-   [10. Experiment Management and
    Reproducibility](#10-experiment-management-and-reproducibility)
-   [11. Team Workflow and Git Rules](#11-team-workflow-and-git-rules)
-   [12. Compute and Checkpointing](#12-compute-and-checkpointing)
-   [13. Reports and Deliverables](#13-reports-and-deliverables)
-   [14. Research Topics](#14-research-topics)
-   [15. Running the Project](#15-running-the-project)
-   [16. Important Project Rules](#16-important-project-rules)

------------------------------------------------------------------------

## 1. Project Overview

The project is divided into two connected milestones.

### Milestone 1 --- Encoder and Classification

1.  Build a reproducible subset of ImageNet containing the team's
    assigned ten classes.
2.  Train a convolutional VAE from scratch using all TRAIN images.
3.  Analyse the learned latent space.
4.  Use the VAE encoder for classification through frozen probes and
    fine-tuning.
5.  Compare the encoder-based classifiers with a supervised baseline and
    a pretrained reference.
6.  Evaluate label efficiency using 10% of the training labels.

### Milestone 2 --- Classifiers, Generation, and GANs

1.  Train and compare three advanced image-classifier families from
    random initialization.
2.  Select the best advanced classifier using validation macro-F1.
3.  Compare five optimizers on that classifier.
4.  Generate images using the VAE decoder and evaluate generation
    quality.
5.  Extend the VAE into a VAE-GAN by adding a discriminator.
6.  Compare the VAE and VAE-GAN representations and generated samples.
7.  Test whether class-conditional VAE-GAN images improve
    classification.

The dataset and split definitions remain the same throughout both
milestones. The selected Milestone 1 VAE is reused in Milestone 2 unless
a change is explicitly justified and documented.

------------------------------------------------------------------------

## 2. Project Objectives

-   Build a clean and reproducible image dataset from the assigned
    ImageNet classes.
-   Implement and train a convolutional VAE from scratch.
-   Understand and diagnose posterior collapse, active latent units, and
    reconstruction quality.
-   Analyse latent representations using projections, traversals, and
    interpolations.
-   Evaluate frozen and fine-tuned VAE encoders for classification.
-   Compare supervised and unsupervised representation learning.
-   Train convolutional and transformer-based image classifiers from
    scratch.
-   Compare optimizers under controlled training conditions.
-   Generate images with a VAE decoder and a VAE-GAN.
-   Evaluate generation using FID and KID.
-   Investigate whether generated images help, hurt, or make no
    difference to classification.
-   Maintain reproducible experiments and an auditable Git history.

------------------------------------------------------------------------

## 3. Dataset and Evaluation Protocol

### 3.1 Dataset

Each team receives ten ImageNet-1k (ILSVRC-2012) classes, identified by
their WordNet IDs.

The target subset contains approximately 13,500 images and is stored as
64 × 64 RGB images. The subset builder must:

-   Extract only the ten assigned classes.
-   Resize/crop images using a documented method.
-   Convert images to RGB.
-   Handle grayscale and CMYK images.
-   Record images that were converted or rejected and explain why.
-   Reproduce the same subset when run again on the same raw source.

ImageNet access terms must be accepted where required. Raw images and
derived dataset images must not be committed to this repository or
redistributed.

### 3.2 Splits

  -----------------------------------------------------------------------
  Split                   Definition              Use
  ----------------------- ----------------------- -----------------------
  TRAIN                   Remaining images after  Model fitting
                          holding out 10% of      
                          available training      
                          images per class for    
                          validation              

  VAL                     Stratified 10% holdout  Model selection,
                          from the available      hyperparameters, early
                          training images         stopping

  TEST                    50 official ILSVRC-2012 Final evaluation
                          validation images per   
                          class; 500 images total 
  -----------------------------------------------------------------------

The split index files must be saved and reused throughout both
milestones.

### 3.3 Label subsets

A fixed-seed, class-stratified 10% labelled subset of TRAIN is created
once and saved as an index file. The same subset is reused for all
10%-label experiments and in both milestones.

The VAE is always trained on all TRAIN images, including experiments
where downstream classifiers use only 10% of the labels.

### 3.4 Evaluation discipline

-   Fit preprocessing, normalization, models, and probes using TRAIN
    only.
-   Make model and hyperparameter choices using VAL.
-   Evaluate each final model once on TEST.
-   Never use TEST results to choose models, settings, thresholds, or
    methods.
-   The pretrained ImageNet reference has already seen the broader
    ImageNet training data; treat it as an upper reference and compare
    it with the other models on TEST only.
-   Keep the dataset and split definitions fixed across both milestones.

------------------------------------------------------------------------

## 4. System Architecture

The project uses shared data and training infrastructure. The VAE then
provides representations and a decoder that feed several downstream
experiments.

``` text
                         ImageNet-1k
                      Assigned 10 classes
                              |
                              v
                    Data Preparation (M1)
                 Subset builder / preprocessing
                  TRAIN / VAL / TEST indexes
                              |
                              v
                   Shared Training Framework
             Data loaders / trainer / metrics / logs
                  checkpoints / tables / configs
                              |
               +--------------+--------------+
               |                             |
               v                             v
        MILESTONE 1                    MILESTONE 2
       VAE Representation             Advanced Classifiers
               |                      ResNet-type CNN
        +------+-------+               Efficient CNN
        |              |                    ViT
        v              v                     |
      Encoder        Decoder                 v
        |              |              Best classifier
        |              |                     |
        v              v                     v
   Latent Analysis   Reconstruction      Optimizer Study
   t-SNE / UMAP      and Sampling        SGD / RMSprop
   Traversals                            Adam / AdamW
   Interpolations                        NAdam
   Linear / MLP probes                         |
        |                                      v
        v                               Best optimizer
  Encoder Classification                      |
  Fine-tuning                                  |
  Supervised baseline                          |
  Pretrained reference                         |
        |                                      |
        +------------------+-------------------+
                           |
                           v
                    VAE-GAN (M2)
               VAE Encoder + Decoder
                    + Discriminator
                           |
                           v
                Class-conditional samples
                    FID / KID / agreement
                           |
                           v
                Synthetic-data augmentation
                 Ratios: 0, 0.25, 0.5, 1
                           |
                           v
                 Classification comparison
                  10% and 100% labels
                           |
                           v
                  Final evaluation/report
```

### 4.1 Shared infrastructure

The common training framework is used by the VAE and classifier
experiments. It should support:

-   Data loading and configured augmentation.
-   A common training loop.
-   A fixed maximum step budget.
-   Validation and early stopping.
-   Metrics and training curves.
-   Checkpoint saving and resuming.
-   JSON run records.
-   Table generation from run records.

### 4.2 Main model interfaces

The team must agree on the following interfaces before parallel
implementation:

-   Dataset array shape, dtype, channel order, normalization, labels,
    and split indexes.
-   VAE encoder outputs: latent mean and log-variance.
-   VAE decoder input and output conventions.
-   Classifier input and logits output.
-   Training configuration and optimizer/scheduler settings.
-   Checkpoint contents and naming.
-   JSON run-record schema.

------------------------------------------------------------------------

## 5. Team Roles and Responsibilities

The team has five technical ownership areas. Each member owns their
code, experiments, analysis, figures, and the
Methods/Architectures/Results text related to their work.

### Member 1 --- Data & Generation

**Milestone 1** - Build the ImageNet subset, split indexes, and tests. -
Produce dataset statistics and example images (Table 1.1). -
Train/evaluate the pretrained reference network. - Implement a custom
AdamW optimizer and test it against the library implementation.

**Milestone 2** - Implement prior and class-conditional generation. -
Build the FID/KID evaluation pipeline. - Evaluate classifier agreement
on class-conditional generated samples. - Build FID monitoring and
sample-grid logging for VAE-GAN training.

### Member 2 --- VAE & VAE-GAN

**Milestone 1** - Implement the convolutional VAE and its loss. - Run
the six-run VAE settings study. - Analyse active latent units and
posterior collapse. - Select and freeze the final VAE. - Maintain
checkpoint records, SHA-256 hashes, and checkpoint evaluation support.

**Milestone 2** - Add and train the discriminator. - Define all VAE-GAN
loss terms and weights. - Apply and document adversarial-training
stability techniques. - Record failure cases and produce failure-case
figures.

### Member 3 --- Latent Analysis & Comparison

**Milestone 1** - Implement latent-space analysis: t-SNE/UMAP,
traversals, and interpolations. - Implement linear and one-hidden-layer
MLP probes using frozen latent means. - Produce the TEST confusion
matrix for the best eligible classifier and Table 1.3. - Generate the
Git contribution table and weekly commit chart.

**Milestone 2** - Compare VAE and VAE-GAN reconstructions,
interpolations, and encoder probe accuracy. - Implement and train a
Vision Transformer adapted to 64 × 64 images. - Produce the architecture
diagram. - Produce the model cost comparison (Table 2.6).

### Member 4 --- Fine-tuning & Augmentation

**Milestone 1** - Implement the encoder-plus-classification-head
wrapper. - Train the fine-tuned encoder. - Train the supervised baseline
using the same encoder architecture from random initialization. - Run
the 10%-label efficiency study and produce Table 1.4.

**Milestone 2** - Implement and train an efficient CNN
(EfficientNet/MobileNet-type). - Build the synthetic-data mixing
pipeline. - Run the augmentation study at ratios 0, 0.25, 0.5, and 1,
using 10% and 100% labelled data. - Produce Table 2.5 and the
accuracy-versus-synthetic-ratio figure.

### Member 5 --- Training Framework & Optimisers

**Milestone 1** - Build and maintain the shared training framework. -
Define the run-record schema. - Implement table-generation scripts. -
Start the ResNet-type classifier used to test the framework.

**Milestone 2** - Finish and train the ResNet-type classifier. - Produce
its architecture diagram. - Run and coordinate the optimizer study. -
Produce Table 2.2 and optimizer figures. - Regenerate all tables from
run records and verify reproducibility.

### Management and documentation duties

These duties are separate from technical ownership:

  -----------------------------------------------------------------------
  Duty                                Responsibilities
  ----------------------------------- -----------------------------------
  Team leader                         Weekly coordination, agenda, task
                                      board, deadlines, blockers,
                                      interface agreement, teaching-team
                                      contact, repository administration

  Compute scheduler                   Distribute experiments across
                                      members' Colab accounts and track
                                      GPU workload

  Oral readiness lead                 Code walkthroughs, mock orals,
                                      second-reader pairing, checking
                                      reproducibility of reported numbers

  Protocol checker                    Verify TEST discipline, trial
                                      limits, committed predictions,
                                      consistent training rules, and run
                                      records

  Report editor                       Assemble PDFs, check required
                                      tables/figures, formatting,
                                      citations, and AI-tool disclosure
  -----------------------------------------------------------------------

The team leader coordinates but does not take ownership away from the
technical member responsible for a module.

------------------------------------------------------------------------

## 6. Milestone 1 --- Encoder and Classification

### 6.1 Convolutional VAE

Implement a convolutional VAE from scratch in PyTorch or TensorFlow.
Standard layers, optimizers, and data loaders are allowed; pretrained
weights and ready-made VAE classes are not.

The encoder outputs a mean and log-variance for each latent dimension.
Use the reparameterization trick to sample a latent vector, then pass it
through the decoder to reconstruct the 64 × 64 image.

The loss is:

\[ `\mathcal{L}`{=tex} = `\mathcal{L}`{=tex}*{reconstruction} +
`\beta `{=tex}D*{KL}(q(z\|x)\|p(z)) \]

The report must state the reconstruction likelihood, scaling of both
loss terms, and justification.

### 6.2 Six-run VAE settings study

Starting from a justified default, change one setting at a time:

-   Two alternative latent sizes.
-   Two alternative values of β, with β = 1 included among the three
    values.
-   KL warm-up enabled or disabled.

This gives six runs with the same epoch budget.

For each run, report on VAL:

-   Reconstruction error using the same metric.
-   KL term.
-   Negative ELBO computed with β = 1.
-   Number of active latent units.
-   Training time.
-   Peak GPU memory.

A latent dimension is active when the variance of its posterior mean
across VAL images exceeds 0.01.

Select the VAE using a stated VAL criterion. Use the selected VAE for
subsequent experiments and Milestone 2 unless a documented change is
required.

### 6.3 Latent-space analysis

-   Project VAL latent means to two dimensions using t-SNE or UMAP,
    coloured by class.
-   Traverse selected active latent dimensions and show their effect on
    generated images.
-   Interpolate between images from two different classes.
-   Identify and discuss overlapping classes.

### 6.4 Classification using the encoder

Evaluate:

1.  **Frozen linear probe:** Train on latent means.
2.  **Frozen MLP probe:** One hidden layer, trained on latent means.
3.  **Fine-tuned encoder:** Attach a classification head and train
    end-to-end using cross-entropy.
4.  **Supervised baseline:** Same encoder architecture, random
    initialization, trained with labels only.
5.  **Pretrained reference:** An ImageNet-1k-pretrained model (for
    example ResNet-18), fine-tuned on TRAIN. State its input size. Treat
    it as an upper reference and compare on TEST only.

Explain why the frozen probes use the latent mean rather than a sampled
latent vector.

### 6.5 Label-efficiency study

Retrain the following with 10% of TRAIN labels:

-   Linear probe.
-   Fine-tuned encoder.
-   Supervised baseline.

Use the same fixed class-stratified labelled subset for all three.
Repeat each with three seeds and report mean and standard deviation.

### 6.6 Milestone 1 required results

  -----------------------------------------------------------------------
  Table                               Comparison
  ----------------------------------- -----------------------------------
  1.1 Dataset                         Assigned classes and dataset
                                      splits; image counts and
                                      converted/rejected files

  1.2 VAE settings                    Six runs and their reconstruction,
                                      KL, negative ELBO, active units,
                                      time, and memory

  1.3 Classifiers                     Linear probe, MLP probe, fine-tuned
                                      encoder, supervised baseline,
                                      pretrained reference

  1.4 Label efficiency                Three eligible classifiers at 10%
                                      labels, compared with their 100%
                                      results
  -----------------------------------------------------------------------

Required figures include example images, VAE training curves, VAL
reconstructions, latent projections, traversals, interpolations, and the
TEST confusion matrix of the best eligible classifier.

------------------------------------------------------------------------

## 7. Milestone 2 --- Classifiers, Generation, and GANs

Keep the Milestone 1 dataset and splits. Build on the selected VAE and
earlier classifiers. If a model changes, document the change and rerun
every Milestone 2 result that depends on the changed version.

### 7.1 Advanced classifiers

Train three classifier families from random initialization, without
pretrained weights:

-   Residual convolutional network (ResNet or ConvNeXt variant).
-   Efficient convolutional network (EfficientNet or MobileNet variant).
-   Vision Transformer adapted to 64 × 64 images.

Use the same augmentation, step budget, and early-stopping rule. Run at
most eight hyperparameter trials per model.

Compare the three models with each other, the Milestone 1 classifiers,
and the pretrained reference (TEST comparison only). Select the best of
the three advanced classifiers by VAL macro-F1.

### 7.2 Optimizer study

Retrain the best advanced classifier using:

1.  SGD with Nesterov momentum.
2.  RMSprop.
3.  Adam.
4.  AdamW.
5.  NAdam.

For each optimizer:

-   Sweep five learning rates on a log scale at 100% labels.
-   At its best learning rate, test two other values of one key setting:
    -   Momentum for SGD and RMSprop.
    -   β₂ for Adam and NAdam.
    -   Weight decay for AdamW.
-   This gives seven runs per optimizer and 35 runs total.
-   Keep model, augmentation, batch size, learning-rate schedule, and
    step budget fixed.
-   Select the best setting by VAL macro-F1 and run it with two
    additional seeds, for three seeds total.
-   Select the overall best setting using mean VAL macro-F1 across its
    three seeds.
-   Evaluate the best classifier from the optimizer study once on TEST.

Implement the update rule of one optimizer (for example AdamW) and show
that it matches the library version on a small problem.

### 7.3 Generation with the VAE decoder

-   Generate at least 64 prior samples.
-   Generate class-conditional images using either a conditional VAE or
    a distribution fitted to each class's latent means.
-   Choose and justify one method.
-   Show samples for every class.
-   Evaluate every generator using FID and KID against TRAIN, with
    10,000 generated images per model and the same implementation
    throughout.
-   Do not use VAL for FID/KID.
-   Evaluate class-conditional sample classifier agreement using the
    best classifier from the optimizer study.

### 7.4 VAE-GAN

Add a discriminator trained from scratch to judge decoder outputs. Train
the encoder, decoder, and discriminator together.

Requirements:

-   State every loss term and its weight.
-   Do not use pretrained networks in any VAE-GAN loss.
-   Document stability methods and every failure, including mode
    collapse or a discriminator that wins too early.
-   Preserve run records for failures.
-   Compare VAE and VAE-GAN reconstructions, unconditional samples,
    class-conditional samples, FID, KID, and linear-probe accuracy.
-   Explain whether adversarial training changed the learned
    representation.

### 7.5 Generated images as training data

Add class-conditional VAE-GAN samples to TRAIN in equal numbers per
class, using these ratios:

-   0 generated images per labelled real image.
-   0.25 generated images per labelled real image.
-   0.5 generated images per labelled real image.
-   1 generated image per labelled real image.

Train both:

-   The best classifier from the optimizer study, using its selected
    optimizer setting.
-   The fine-tuned VAE encoder.

Run at 10% and 100% labels, keeping other settings fixed. Reuse earlier
ratio-0 runs where valid. At 10% labels, anything in the generation
pipeline that requires labels may use only the labelled 10% of TRAIN.

Report whether generated images help, hurt, or make no difference. A
negative result is acceptable if supported by the experiments.

### 7.6 Milestone 2 required results

  -----------------------------------------------------------------------
  Table                               Comparison
  ----------------------------------- -----------------------------------
  2.1 Advanced classifiers            Three advanced classifiers,
                                      Milestone 1 classifiers, and
                                      pretrained reference

  2.2 Optimizers                      Five optimizers, learning-rate and
                                      key-setting comparisons, three-seed
                                      results

  2.3 Generation                      VAE and VAE-GAN generation, FID,
                                      KID, classifier agreement,
                                      reconstruction MSE

  2.4 Representation                  Linear probes on VAE and VAE-GAN
                                      encoders

  2.5 Augmentation                    Synthetic ratios at 10% and 100%
                                      labels for the selected classifier
                                      and fine-tuned encoder

  2.6 Cost                            Parameters, training time, GPU
                                      memory, per-image
                                      generation/inference time, hardware
  -----------------------------------------------------------------------

Required figures include classifier training/validation curves,
optimizer learning-rate curves, generated sample grids, VAE/VAE-GAN
reconstruction comparisons, interpolation comparisons, loss curves, FID
during VAE-GAN training, accuracy versus synthetic ratio, and failure
cases.

------------------------------------------------------------------------

## 8. Project Timeline

The plan assumes the team starts in Week 9, with Milestone 1 internally
ready by the end of Week 11 and Milestone 2 internally ready by the end
of Week 15. Week 12 and Week 16 are reserved as buffers for oral
assessments, fixes, and report polishing. The assumed official deadlines
must be shifted if the actual course dates differ.

  -----------------------------------------------------------------------
  Week                    Main focus              Key deadlines and
                                                  outputs
  ----------------------- ----------------------- -----------------------
  **9**                   Foundations (M1)        Tuesday: dataset array
                                                  and split files.
                                                  Wednesday: framework v0
                                                  merged. Thursday: six
                                                  VAE runs launched.

  **10**                  VAE choice and encoder  Monday: six VAE runs
                          classifiers             complete. Tuesday: VAE
                                                  selected/frozen and
                                                  framework v1.
                                                  Wednesday: table
                                                  script. Thursday: Table
                                                  1.2.

  **11**                  Label efficiency, TEST, Monday: M1 settings
                          M1 finish               frozen. Tuesday:
                                                  label-efficiency runs
                                                  complete. Wednesday:
                                                  final M1 TEST
                                                  evaluations. Thursday:
                                                  tables and report
                                                  sections. Friday: M1
                                                  ready.

  **12**                  M1 buffer; M2 begins    Thursday: ViT,
                                                  efficient CNN, and
                                                  ResNet trials complete.
                                                  Friday: best advanced
                                                  classifier announced.
                                                  Mock oral and fixes.

  **13**                  Optimizer sweep and     Monday: optimizer run
                          VAE-GAN refinement      list distributed.
                                                  Tuesday: FID monitor
                                                  ready. Thursday: sweep
                                                  runs complete. Friday:
                                                  VAE-GAN frozen and 35
                                                  sweep runs collected.

  **14**                  Seeds, synthetic data,  Monday: VAE-GAN
                          augmentation starts     checkpoint confirmed.
                                                  Tuesday: synthetic sets
                                                  ready and optimizer
                                                  seeds complete.
                                                  Wednesday: best
                                                  classifier chosen and
                                                  TEST. Thursday: Table
                                                  2.2 and classifier
                                                  agreement.

  **15**                  M2 finish               Tuesday: augmentation
                                                  runs complete.
                                                  Wednesday: Tables 2.3,
                                                  2.5, and 2.6. Thursday:
                                                  tables regenerated and
                                                  report sections.
                                                  Friday: M2 ready.

  **16**                  Buffer only             No new experiments.
                                                  Report polish, oral
                                                  preparation, and fixes.
  -----------------------------------------------------------------------

### 8.1 Critical dependency chain

``` text
Week 9:
M1 dataset (Tue)
   ├──> M5 framework smoke test
   ├──> M2 real-data VAE run
   └──> M4 initial classifier trials

Week 10:
M2 selected VAE (Tue)
   ├──> M3 latent analysis
   └──> M4 fine-tuning

Week 11:
M3 probe settings (Mon)
   └──> M4 label-efficiency runs (Tue)
         └──> TEST (Wed)
               └──> M3 Table 1.3 (Thu)

Week 12:
M3 + M4 classifier trials (Thu)
   └──> M5 best-classifier decision (Fri)

Week 13:
M5 optimizer run list (Mon)
   └──> Team optimizer runs (Thu)
         └──> M5 collection (Fri)

Week 14:
M2 VAE-GAN checkpoint (Mon)
   └──> M1 synthetic sets (Tue)
         └──> M4 augmentation (Wed onward)

M5 best classifier (Wed)
   ├──> M1 classifier agreement
   └──> M4 augmentation experiments

Week 15:
M1 + M2 + M4 outputs (Tue)
   └──> M3 Table 2.6 (Wed)
         └──> M5 table regeneration (Thu)
```

When a producer misses a due date, raise it at the Wednesday gate check.
Consumers should continue using an agreed placeholder (random tensors, a
previous checkpoint, or a dummy sample set) until the real output is
available.

------------------------------------------------------------------------

## 9. Repository Structure

The following is the intended high-level repository organization. Module
owners may add files as implementation requires, while preserving the
shared interfaces and result locations.

``` text
CI_Project/
├── README.md
├── .gitignore
│
├── configs/
│   ├── base.yaml
│   ├── dataset.yaml
│   ├── vae.yaml
│   ├── vae_gan.yaml
│   ├── classifiers/
│   └── optimizers/
│
├── data/
│   ├── raw/                  # Never commit or redistribute
│   ├── processed/            # Keep large data outside Git
│   └── splits/               # Split/index definitions
│
├── src/
│   ├── data/
│   ├── models/
│   │   ├── vae/
│   │   ├── vae_gan/
│   │   └── classifiers/
│   ├── train/
│   ├── optim/
│   ├── generation/
│   ├── analysis/
│   ├── evaluation/
│   ├── studies/
│   └── tools/
│
├── tests/
│
├── results/
│   ├── runs/                 # One JSON record per run
│   ├── tables/               # Generated CSV tables
│   ├── figures/
│   ├── predictions.md
│   └── checkpoints.csv       # Checkpoint paths and SHA-256 hashes
│
├── checkpoints/              # Store weights externally; do not commit
│
├── docs/
│   ├── framework.md
│   ├── design_decisions/
│   └── changes_m2.md
│
├── notebooks/
└── report/
    ├── milestone_1.pdf
    └── milestone_2.pdf
```

Large datasets and model checkpoints must remain in cloud storage and
must not be committed to Git. Update this structure to match the actual
implementation, and keep each module's README documentation close to its
code where appropriate.

------------------------------------------------------------------------

## 10. Experiment Management and Reproducibility

### 10.1 Run records

Every training run must write one JSON record under `results/runs/`,
including failed and abandoned runs.

Each record must include:

-   Member who ran it.
-   Git commit hash.
-   Full configuration and seed.
-   GPU/hardware.
-   Training time.
-   Peak GPU memory.
-   Final metrics.
-   Enough information to identify the model, study, and run.

A resumed run updates the same record and accumulates its training time.

### 10.2 Predictions before experiments

Before each main study, its owner commits a prediction to
`results/predictions.md`, including their name and reasoning.

Required prediction entries cover:

-   VAE settings.
-   Label efficiency.
-   Three advanced classifiers.
-   Optimizer study.
-   VAE versus VAE-GAN.
-   Generated images as training data.

A prediction may be wrong; the purpose is to document expectations
before observing results.

### 10.3 Tables and checkpoints

-   Generate all tables from JSON run records; do not manually enter
    results.
-   Keep model weights for every model included in the tables in cloud
    storage.
-   List checkpoint locations and SHA-256 hashes in
    `results/checkpoints.csv`.
-   Provide one script that evaluates a listed checkpoint on VAL or
    TEST.
-   Provide a way to reproduce at least one table from the committed run
    records.

### 10.4 Controlled comparisons

For classifier experiments:

-   Use the same augmentation.
-   Use the same validation-based early-stopping rule.
-   Use the same maximum number of training steps, not epochs.
-   Use at most eight hyperparameter trials per model, all at 100%
    labels.
-   Reuse selected settings unchanged at 10% labels and at each
    synthetic ratio.
-   At 10% labels, use three seeds on the same fixed labelled subset and
    report mean and standard deviation.

The optimizer-study runs are exempt from the eight-trial limit.

------------------------------------------------------------------------

## 11. Team Workflow and Git Rules

### 11.1 Weekly workflow

-   **Monday:** Team sync, agenda, priorities, and blockers.
-   **Wednesday:** Gate check, dependency review, and escalation of
    missed deliverables.
-   **Friday:** Delivery check and review of the week's merged work.

Every task must have an owner and due day. A producer's deliverable must
be due before its consumer's dependent task.

### 11.2 Git rules

-   Use one private GitHub repository and keep it private until marks
    are published.
-   Every member commits from their own account with consistent name and
    email.
-   Commit regularly throughout every week with descriptive messages.
-   Never force-push.
-   Merge pull requests using **Create a merge commit**; do not squash
    or rebase merge.
-   Do not delete a branch before it is merged.
-   Keep data, images, and model checkpoints out of Git using
    `.gitignore`.
-   Tag the submitted commits `m1-final` and `m2-final`.
-   Cite public code and research sources; adapt public code rather than
    copying it.
-   Code sharing between teams is not allowed.

### 11.3 Code review and oral readiness

Use second-reader pairings:

-   Member 1 reviews Member 2.
-   Member 2 reviews Member 3.
-   Member 3 reviews Member 4.
-   Member 4 reviews Member 5.
-   Member 5 reviews Member 1.

Every member must be able to explain and modify any part of the code,
interpret the team's results, reproduce reported numbers, and explain
their own commits during the oral assessment.

### 11.4 Contribution report

Each milestone report includes:

-   A table generated from Git history showing each member's commits,
    active days, code lines added/removed, and main files.
-   Separate listings for notebooks and non-code files such as JSON
    records, split indexes, and CSV results.
-   A chart of weekly commits per member.
-   The script or command used to generate the contribution report.

The Git history is reviewed for authorship and contribution quality;
commit count alone does not determine marks.

------------------------------------------------------------------------

## 12. Compute and Checkpointing

The project is designed around the free Google Colab tier with one
NVIDIA T4 GPU, while allowing members to use their own accounts.

-   Distribute GPU-intensive runs across team members' accounts.
-   Track which member and hardware ran each experiment.
-   Save checkpoints regularly to Google Drive.
-   Checkpoints must include model weights, optimizer state,
    learning-rate scheduler state, epoch, and step count.
-   Every training script must resume from its latest checkpoint.
-   Store the dataset as one array file, copy it into the active
    session, and load it into memory rather than reading thousands of
    individual images from Drive.
-   If other hardware is used, record it in the run record and report.

If time becomes limited, reduce work in this order:

1.  Reduce the number of trials per model, while still recording every
    run.
2.  Reduce step budgets equally across comparable models.
3.  Reduce the number of seeds at 100% labels.

Do not compromise split discipline, run records, or honest reporting.

------------------------------------------------------------------------

## 13. Reports and Deliverables

Each milestone is submitted as a PDF in `report/`.

Required report sections:

1.  **Summary:** One page with the main numbers and main finding.
2.  **Data and splits:** Classes, data source, split sizes, and
    index-file generation.
3.  **Methods:** Models, losses, selected settings, and justifications.
4.  **Network architectures:** Block diagrams, input/output sizes,
    parameter counts, and which parts are pretrained, trained from
    scratch, frozen, or fine-tuned.
5.  **Protocol:** Data splits, seeds, hardware, and training time for
    every run, including cumulative time across sessions.
6.  **Results:** Every required table and figure, each followed by
    interpretation. For main studies, compare the results with the
    prediction committed beforehand.
7.  **Discussion:** What worked, what did not, why, quality versus cost,
    and limitations.
8.  **Contribution report:** Git table, weekly chart, and a short
    statement of each member's work.
9.  **AI-tool disclosure:** Tools used and what they were used for.

The oral assessment covers the required results, interpretation,
protocol, reproducibility, code quality, individual contribution, and
the ability to explain and modify the implementation.

------------------------------------------------------------------------

## 14. Research Topics

The team is expected to research and cite sources for:

-   Evidence Lower Bound (ELBO).
-   Reparameterization trick.
-   β-weighting and KL warm-up / KL annealing.
-   Posterior collapse and active latent units.
-   Convolutional image classifiers.
-   Vision Transformers.
-   Adaptive optimizers and their hyperparameters.
-   GANs and convolutional GAN design.
-   VAE-GAN architecture and training.
-   Class-conditional generation.
-   Adversarial-training stability.
-   FID and KID metrics.

Each technical owner should document the research relevant to their
implementation and cite all sources used.

------------------------------------------------------------------------

## 15. Running the Project

The exact commands depend on the final framework and module entry
points. Each module owner must document its commands and expected
outputs in the relevant module README or `docs/` page.

At minimum, the repository should provide documented commands or scripts
to:

1.  Rebuild the dataset subset from the permitted raw ImageNet source.
2.  Verify the split/index files.
3.  Run tests.
4.  Launch and resume a training run from a configuration.
5.  Evaluate a registered checkpoint on VAL or TEST.
6.  Generate tables from run records.
7.  Reproduce at least one reported table.
8.  Generate the required figures and contribution report.

Do not add unverified commands here; update this section once the actual
entry points and environment setup are finalized.

------------------------------------------------------------------------

## 16. Important Project Rules

1.  Never use TEST to select or tune a model.
2.  Keep the same dataset and split definitions across both milestones.
3.  Train the VAE on all TRAIN images.
4.  Apply the same classifier augmentation, early stopping, and step
    budget for fair comparisons.
5.  Respect the maximum of eight hyperparameter trials per model, except
    for the separately specified optimizer study.
6.  Use the same fixed 10%-label subset and three seeds for 10%-label
    experiments.
7.  Do not use pretrained weights in the VAE, advanced Milestone 2
    classifiers, or VAE-GAN loss.
8.  Keep raw images, processed image data, and model checkpoints out of
    Git.
9.  Record every run, including failures and abandoned experiments.
10. Generate tables from run records, not by hand.
11. Report negative results and failures honestly.
12. Keep individual contributions visible and reproducible.

------------------------------------------------------------------------

## Project Sources

This README is based on the team's **CSE473 Team Plan --- Roles,
Week-by-Week Timeline and Team Rules** and the official **CSE473
Computational Intelligence Project Description, Fall 2026**. Where
implementation details are not yet fixed, this README describes the
required deliverable rather than inventing a command, configuration, or
implementation choice.
