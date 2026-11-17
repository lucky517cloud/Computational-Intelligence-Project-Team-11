
# Interface Control Document (ICD)

**Project:** Team T42 – CSE473 Computational Intelligence  
**Institution:** Ain Shams University  
**Status:** Working Baseline  
**Last Updated:** 17 November 2026

---

# 1. Purpose

This document defines the software architecture, module boundaries, data contracts, and interfaces for Team T42's Computational Intelligence project.

The ICD establishes common interfaces that allow team members to develop their assigned components independently while maintaining compatibility during integration.

The document focuses exclusively on **software architecture and interfaces**.

# 2. Scope

## 2.1 In Scope

- Software architecture and module responsibilities.
- Data exchange between modules.
- Dataset structure and preprocessing.
- Configuration-file-based communication.
- Shared training framework.
- Model interfaces.
- Evaluation and experiment outputs.
- Reproducibility and software integration requirements.

## 2.2 Out of Scope

- Hardware architecture.
- Detailed implementation of individual algorithms.
- Detailed mathematical derivations of model architectures.
- Experimental results and performance analysis.

# 3. Development Environment

| Component | Selected Configuration |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow |
| Development Environment | Google Colab |
| Dataset Format | NumPy NPZ |
| Image Format | RGB |
| Image Dimensions | 64 × 64 |
| Tensor Layout | NHWC |
| Image Value Range | [-1, 1] |
| Module Communication | Configuration Files |
| Training Architecture | Shared Training Engine |
| Python Version | TBD |
| TensorFlow Version | TBD |

Exact Python and library versions shall be specified in the environment configuration before the experiments are finalized.

# 4. System Architecture

The project consists of interconnected software modules responsible for dataset preparation, model development, training, evaluation, and analysis.

## 4.1 High-Level Architecture

```text
                 RAW IMAGE DATASET
                         |
                         v
                DATASET PREPARATION
                         |
             +-----------+-----------+
             |                       |
             v                       v
         dataset.npz           SPLIT INDICES
             |                 TRAIN / VAL / TEST
             +-----------+-----------+
                         |
                         v
                  DATA LOADER
                         |
                         v
                  MODEL MODULES
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
         VAE          CLASSIFIERS    VAE-GAN
          |              |              |
          +--------------+--------------+
                         |
                         v
                SHARED TRAINING ENGINE
                         |
              +----------+----------+
              |                     |
              v                     v
          CHECKPOINTS           RUN RECORDS
              |                     |
              +----------+----------+
                         |
                         v
                    EVALUATION
                         |
                         v
                 ANALYSIS & REPORTS
```

## 4.2 Module Responsibilities

| Module | Responsibility |
|---|---|
| Data Preparation | Dataset construction, preprocessing, filtering, and splitting |
| VAE | Variational Autoencoder implementation and training |
| VAE-GAN | VAE extension with a discriminator |
| Latent Analysis | Latent-space visualization, interpolation, and representation analysis |
| Classification | Classifier implementations and encoder fine-tuning |
| Training Framework | Shared training engine and optimizer experiments |
| Evaluation | Metrics, model comparison, and generated-image evaluation |
| Reporting | Tables, figures, and experiment summaries |

# 5. Dataset Interface

## 5.1 Dataset Description

The dataset consists of ten selected ImageNet classes.

The image preprocessing pipeline produces RGB images with dimensions of 64 × 64 pixels.

The dataset contains approximately 11,700 training-pool images across the ten classes.

The required dataset partitions are:

- TRAIN: Training images.
- VAL: 10% of each class's training images.
- TEST: 500 official validation images, consisting of 50 images per class.

The TEST dataset shall only be used for final evaluation.

## 5.2 Class Mapping

The following mapping shall be used consistently throughout the project.

| Label | Class Name | WordNet ID |
|---|---|---|
| 0 | agama | n01687978 |
| 1 | boa constrictor | n01742172 |
| 2 | horned viper | n01753488 |
| 3 | Chihuahua | n02085620 |
| 4 | Japanese spaniel | n02085782 |
| 5 | joystick | n03602883 |
| 6 | monitor | n03782006 |
| 7 | radio telescope | n04044716 |
| 8 | stopwatch | n04328186 |
| 9 | bubble | n09229709 |

Integer labels must remain consistent across all model implementations and evaluation modules.

## 5.3 Image Preprocessing

The selected preprocessing approach is Option C.

The preprocessing pipeline shall follow these steps:

1. Load the original image.
2. Convert the image to RGB.
3. Resize the image while preserving its original aspect ratio.
4. Apply a center crop to obtain dimensions of 64 × 64.
5. Normalize pixel values to the range [-1, 1].
6. Store the image using NHWC tensor layout.

The resulting image tensor shall have the following shape:

```python
(N, 64, 64, 3)
```

Images shall not be stretched directly into square dimensions.

The exact interpolation method shall be documented by the dataset implementation.

## 5.4 Dataset Storage Format

The selected storage approach is **Option A**.

All image data and associated metadata shall be stored in one `dataset.npz` file.

The required logical fields are:

| Field | Description |
|---|---|
| images | Preprocessed RGB image arrays |
| labels | Integer class labels |
| WordNet IDs | Corresponding class identifiers |
| filenames | Original image filenames |

The dataset arrays must maintain consistent indexing.

### Dataset Structure

```text
dataset/
│
├── dataset.npz
│
└── splits/
    ├── train_indices
    ├── val_indices
    └── test_indices
```

The exact file extension and serialized key for the WordNet-ID array remain to be finalized.

## 5.5 Split Interface

TRAIN, VAL, and TEST membership shall be stored separately using index files.

Each index refers to a corresponding image in `dataset.npz`.

The data loader shall:

- Load the dataset arrays.
- Load the required split indices.
- Select the corresponding images and labels.
- Preserve the original image-to-label relationship.
- Prevent TEST data from entering the training process.

# 6. Software Module Interfaces

## 6.1 Data Preparation Module

**Responsibility:**

Prepare the dataset for all project modules.

**Inputs:**
- Original image files.
- Class mapping.
- Dataset configuration.

**Outputs:**
- `dataset.npz`.
- TRAIN, VAL, and TEST index files.
- Dataset statistics.
- Example images.

The module shall provide consistent preprocessing and reproducible dataset construction.

## 6.2 VAE Module

**Responsibility:**

Implement and train the Variational Autoencoder.

**Inputs:**
- Training images.
- Validation images.
- VAE configuration.
- Training-engine interface.

**Outputs:**
- Encoder.
- Decoder.
- Model checkpoints.
- Training and validation records.
- Reconstruction results.
- Latent representations.

The encoder must provide an interface that can be consumed by latent-analysis and classification modules.

Exact tensor signatures and latent dimensionality remain TBD.

## 6.3 VAE-GAN Module

**Responsibility:**

Extend the VAE architecture by introducing a discriminator.

The module shall include:

- Encoder.
- Decoder.
- Discriminator.
- Joint training procedure.
- Configurable loss terms and weights.

**Inputs:**
- Training images.
- VAE initialization/checkpoint where applicable.
- VAE-GAN configuration.
- Shared training framework.

**Outputs:**
- Encoder and decoder checkpoints.
- Discriminator checkpoint.
- Training records.
- Reconstruction results.
- Generated images.
- Loss curves.

The discriminator shall be trained from scratch.

No pretrained network shall be introduced into a loss function where prohibited by the assignment.

## 6.4 Latent Analysis Module

**Responsibility:**

Analyze the representations learned by the VAE and VAE-GAN.

The module shall support:

- Latent-space visualization.
- t-SNE and UMAP.
- Latent traversals.
- Image interpolation.
- Class-overlap analysis.
- Linear probes.
- MLP probes.

**Inputs:**
- Encoder checkpoints.
- Dataset images and labels.
- Latent representations.

**Outputs:**
- Visualization figures.
- Probe results.
- Classification metrics.
- Comparison results.

## 6.5 Classification Module

**Responsibility:**

Implement classification models and evaluate the usefulness of learned representations.

The module shall support:

- Fine-tuned VAE encoder.
- Supervised baseline.
- Efficient CNN.
- Vision Transformer.
- ResNet-type network.

**Inputs:**
- Dataset and split indices.
- Model configurations.
- Encoder checkpoints where applicable.
- Shared training framework.

**Outputs:**
- Trained model checkpoints.
- Classification predictions.
- Accuracy.
- Macro-F1.
- Confusion matrices.
- Training records.

## 6.6 Training Framework Module

**Responsibility:**

Provide one common training engine for the project's models.

The framework shall support:

- Data augmentation.
- Early stopping.
- Training-step budgets.
- Checkpoint saving.
- Checkpoint resuming.
- Metric tracking.
- Trial logging.
- Run-record generation.

All model owners shall use the shared framework where applicable.

The framework shall accept model-specific configurations without requiring independent implementations of the common training functionality.

## 6.7 Evaluation Module

**Responsibility:**

Provide standardized evaluation procedures.

The module shall support:

- Classification accuracy.
- Macro-F1.
- Confusion matrices.
- Reconstruction MSE.
- FID.
- KID.
- Classifier agreement.
- Model parameter counts.
- Training time.
- Inference time.
- Peak GPU memory.

Evaluation shall follow the assignment's TRAIN, VAL, and TEST restrictions.

# 7. Configuration Interface

Configuration files shall be the primary mechanism for communicating module settings and experiment parameters.

Each module shall receive its required settings through a documented configuration.

A configuration shall specify, where applicable:

| Configuration Category | Description |
|---|---|
| Dataset | Dataset location and split selection |
| Model | Model architecture and parameters |
| Training | Training budget and settings |
| Optimizer | Optimizer selection and parameters |
| Augmentation | Data augmentation settings |
| Evaluation | Evaluation metrics and split |
| Reproducibility | Random seeds and execution settings |
| Output | Checkpoint and run-record locations |

Every experiment shall retain its effective configuration to allow reproducibility.

The configuration format and exact schema remain TBD.

# 8. Shared Training Engine Interface

All model implementations shall interact with the shared training engine through a common interface.

The logical training workflow is:

```text
Load Configuration
        |
        v
Load Dataset
        |
        v
Initialize Model
        |
        v
Initialize Optimizer
        |
        v
Execute Training
        |
        v
Validate Model
        |
        v
Update Metrics
        |
        v
Save Checkpoint
        |
        v
Generate Run Record
```

The training engine shall provide consistent mechanisms for:

- Training execution.
- Validation.
- Early stopping.
- Checkpoint management.
- Metric recording.
- Experiment tracking.

Exact function signatures and run-record fields shall be defined in the training framework specification.

# 9. Data and Model Exchange

The following exchange rules shall be followed.

| Source | Destination | Exchanged Information |
|---|---|---|
| Dataset Preparation | Data Loader | Dataset arrays and split indices |
| Data Loader | VAE | Training and validation images |
| Data Loader | Classifiers | Images and integer labels |
| VAE | Latent Analysis | Encoder and latent representations |
| VAE | VAE-GAN | VAE initialization/checkpoint where applicable |
| VAE-GAN | Generation | Trained decoder and generation interface |
| VAE-GAN | Latent Analysis | Encoder and latent representations |
| VAE-GAN | Augmentation | Generated images and class labels |
| Model Modules | Training Engine | Model and training configuration |
| Training Engine | Evaluation | Checkpoints and run records |
| Evaluation | Reporting | Metrics and experiment results |

All exchanged data shall follow the agreed dataset and model interfaces.

# 10. Reproducibility and Data Management

The following requirements shall be maintained:

1. Dataset construction must be reproducible.
2. Dataset split membership must remain consistent.
3. Random seeds must be recorded.
4. Effective experiment configurations must be retained.
5. Checkpoints must be associated with their corresponding run records.
6. Failed experiments must remain documented when relevant.
7. Large datasets, images, and checkpoints shall be stored outside the Git repository.
8. Source code and experiment metadata shall remain version-controlled.

The project repository shall remain private until the assessment requirements permit its publication.

# 11. Interface Constraints

The following constraints apply to all modules:

- All images must use RGB representation.
- All model input images must have dimensions of 64 × 64.
- Image tensors must use NHWC layout.
- The image normalization range must be [-1, 1].
- Integer class labels must follow the canonical mapping in Section 5.2.
- Modules must use the shared dataset contract.
- Modules must use the agreed configuration-based communication approach.
- Training functionality must use the common training engine where applicable.
- TEST data must not be used for model selection or hyperparameter tuning.

# 12. Open Interface Decisions

The following implementation details have not yet been finalized.

| Item | Status |
|---|---|
| Python version | TBD |
| TensorFlow version | TBD |
| NumPy and other dependency versions | TBD |
| Configuration file format | TBD |
| Configuration schema | TBD |
| Dataset index-file format | TBD |
| Exact WordNet-ID array key | TBD |
| Dataset array data types | TBD |
| Image interpolation method | TBD |
| Shared training-engine API | TBD |
| Run-record schema | TBD |
| Checkpoint format | TBD |
| VAE latent dimensionality | TBD |
| Encoder/decoder function signatures | TBD |
| VAE-GAN discriminator interface | TBD |
| Classifier output convention | TBD |
| Evaluation API | TBD |

These decisions must be finalized before the affected modules are integrated.

# 13. Change Management

Any modification to a shared interface must be communicated to the affected team members.

Changes to the following items require particular attention:

- Dataset structure.
- Image dimensions.
- Image normalization.
- Class mapping.
- Split-index structure.
- Configuration schema.
- Training-engine interface.
- Model input/output contracts.

Changes shall be documented in the ICD to maintain compatibility across the project.

---

# Appendix A — Dataset Contract Summary

```python
dataset.npz

images:
    Shape: (N, 64, 64, 3)
    Format: RGB
    Layout: NHWC
    Range: [-1, 1]

labels:
    Integer labels: 0-9

WordNet IDs:
    One identifier per image

filenames:
    One filename per image

Split files:
    TRAIN indices
    VAL indices
    TEST indices
```

# Appendix B — Class Mapping

```python
CLASS_MAPPING = {
    0: "n01687978",  # agama
    1: "n01742172",  # boa constrictor
    2: "n01753488",  # horned viper
    3: "n02085620",  # Chihuahua
    4: "n02085782",  # Japanese spaniel
    5: "n03602883",  # joystick
    6: "n03782006",  # monitor
    7: "n04044716",  # radio telescope
    8: "n04328186",  # stopwatch
    9: "n09229709",  # bubble
}
```

