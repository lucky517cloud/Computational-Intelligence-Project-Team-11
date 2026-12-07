# Predictions: Linear and MLP probes on the frozen VAE encoder

**Name:** Hassan Ahmed (Member 3)
**Date:** 7 December 2026
**Encoder:** `vae_z256` (frozen, latent means). Written before any probe was trained.

## 1. Linear probe

**Expected performance:** Good classification performance. Numerically: VAL top-1 accuracy of about **35-50 %** (chance is 10 %), with macro-F1 a few points lower than accuracy.

**Reasoning:**
I expect the linear probe to achieve reasonably good classification performance because the VAE encoder has learned useful latent features that can help distinguish between different classes.
Although the latent space analysis shows some overlap between classes, I believe that the learned representations still contain useful class-related information that a linear classifier can utilize.
However, the overlapping representations may limit the classifier's ability to separate certain classes.

## 2. MLP probe

**Expected performance:** Better than the linear probe. Numerically: VAL top-1 accuracy of about **40-55 %**, which is **0-5 percentage points** above the linear probe.

**Reasoning:**
I expect the MLP probe to outperform the linear probe because it contains a hidden layer with additional trainable parameters, giving it greater representational capacity.
More importantly, the hidden layer and its activation function allow the MLP to learn nonlinear relationships between latent features and construct nonlinear decision boundaries.
This may help the MLP distinguish between classes whose latent representations overlap, where a linear decision boundary may not be sufficient.
However, the improvement is not guaranteed, as the additional parameters may also increase the risk of overfitting.

## 3. Class-wise performance

**Expected easiest class: Radio Telescope.**
I expect Radio Telescope to achieve the best classification performance among the ten classes.
The latent space analysis supports this prediction, as Radio Telescope has the highest same-class nearest-neighbour ratio (0.31), suggesting stronger internal clustering and better separation from other classes.

**Expected hardest class: Boa Constrictor.**
I expect Boa Constrictor to be the most difficult class to classify.
According to the nearest-neighbour overlap analysis, it has the lowest same-class nearest-neighbour ratio (0.10), suggesting weak internal clustering and considerable overlap with other classes.

## 4. Overall prediction

I expect the linear probe to achieve good classification performance, indicating that the VAE encoder has learned useful representations even without supervised training.
I also expect the MLP probe to outperform the linear probe because of its greater representational capacity and ability to learn nonlinear decision boundaries.
Regarding individual classes, I expect Radio Telescope to be the easiest class and Boa Constrictor to be the hardest, based on their respective nearest-neighbour clustering patterns in the latent space.

**Basis for the numbers:** the same-class neighbour share is only 0.10-0.31 against 0.10 for random neighbours, so the latent space is weakly organised by class and I do not expect high accuracy. A probe can still use directions that a nearest-neighbour measure misses, so I expect clearly more than chance. The numeric ranges were proposed with Claude's help from these latent-analysis results, and I adopted them as my predictions.

These predictions will be compared with the actual experimental results to evaluate how well the latent representations support classification.
