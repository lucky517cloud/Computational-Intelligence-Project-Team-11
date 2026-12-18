"""FID and KID for the T42 project (brief, Milestone 2 sections 3 and 4).

Implementation used (name it in the report):
    * Features: Keras InceptionV3 (ImageNet weights, include_top=False, global average
      pooling) -> 2048 numbers per image. The brief allows a pretrained Inception for
      FID and KID only. IMPORTANT: this is NOT the exact network of the original FID
      paper (TF-slim Inception), so our numbers are comparable between OUR models but
      not with published FID values. Use the same code for every model.
    * Metric maths written here (and tested against closed forms).

FID  = |mu1 - mu2|^2 + Tr(S1 + S2 - 2 (S1 S2)^(1/2))     (means and covariances of features)
KID  = unbiased MMD^2 with the polynomial kernel k(x, y) = (x.y / d + 1)^3, averaged over
       random subsets (so it needs no covariance matrix and is unbiased for small N).

Why FID is biased when N is small: the 2048 x 2048 covariance estimated from N images has
rank at most N - 1 (for N < 2048 it is singular), and Tr((S1 S2)^(1/2)) is a nonlinear
function of noisy estimates. The estimate of FID is therefore too high, and gets smaller as
N grows, even when both image sets come from the same distribution. So FID values are only
comparable when computed with the same N: the project uses 10,000 images for every model.

Images may be uint8 (0..255), [0,1] or [-1,1]: say which with value_range.
Needs: tensorflow/keras (for the Inception features), NumPy.
"""
import numpy as np

FEATURE_DIM = 2048
_MODEL_CACHE = {}


# ----------------------------------------------------------------------------- features
def to_uint8(images, value_range="uint8"):
    """Convert images to uint8 0..255 from uint8, [0,1] or [-1,1]."""
    x = np.asarray(images)
    if value_range == "uint8":
        return x.astype(np.uint8)
    if value_range == "[0,1]":
        x = x * 255.0
    elif value_range == "[-1,1]":
        x = (x + 1.0) * 127.5
    else:
        raise ValueError("value_range must be 'uint8', '[0,1]' or '[-1,1]'")
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _inception(weights):
    if weights not in _MODEL_CACHE:
        import keras
        _MODEL_CACHE[weights] = keras.applications.InceptionV3(
            include_top=False, weights=weights, pooling="avg", input_shape=(299, 299, 3))
    return _MODEL_CACHE[weights]


def inception_features(images, value_range="uint8", batch_size=50, weights="imagenet"):
    """Return an (N, 2048) float64 array of Inception features.

    weights="imagenet" for real results; weights=None only for tests (random network).
    """
    import keras
    import tensorflow as tf
    model = _inception(weights)
    x = to_uint8(images, value_range)
    feats = []
    for i in range(0, len(x), batch_size):
        batch = tf.cast(x[i:i + batch_size], tf.float32)
        batch = tf.image.resize(batch, (299, 299), method="bilinear")        # 64x64 -> 299x299
        batch = keras.applications.inception_v3.preprocess_input(batch)       # 0..255 -> [-1, 1]
        feats.append(model(batch, training=False).numpy())
    return np.concatenate(feats).astype(np.float64)


# ----------------------------------------------------------------------------- metrics
def activation_stats(features):
    """Mean vector and covariance matrix of the features (rows = images)."""
    return features.mean(axis=0), np.cov(features, rowvar=False)


def _trace_sqrt_product(sigma1, sigma2):
    """Tr((S1 S2)^(1/2)) for symmetric positive semi-definite S1, S2.

    The eigenvalues of S1 S2 equal those of A S2 A with A = S1^(1/2), which is symmetric, so
    Tr((S1 S2)^(1/2)) = sum of sqrt(eigenvalues of A S2 A). This needs only symmetric
    eigen-decompositions (fast and stable even when a covariance is singular, as it is for
    N < 2048), and avoids the complex numbers a general matrix square root can return.
    """
    w, v = np.linalg.eigh(sigma1)
    a = (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T
    m = a @ sigma2 @ a
    ev = np.linalg.eigvalsh((m + m.T) / 2.0)
    return float(np.sqrt(np.clip(ev, 0.0, None)).sum())


def frechet_distance(mu1, sigma1, mu2, sigma2):
    """Frechet distance between two Gaussians (the FID formula)."""
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2)
                 - 2.0 * _trace_sqrt_product(sigma1, sigma2))


def fid_from_features(feats_a, feats_b):
    mu1, s1 = activation_stats(feats_a)
    mu2, s2 = activation_stats(feats_b)
    return frechet_distance(mu1, s1, mu2, s2)


def _poly_kernel(a, b):
    d = a.shape[1]
    return (a @ b.T / d + 1.0) ** 3


def kid_from_features(feats_a, feats_b, num_subsets=50, subset_size=1000, seed=0):
    """Kernel Inception Distance: returns (mean, std) over random subsets (unbiased MMD^2)."""
    rng = np.random.default_rng(seed)
    m = min(subset_size, len(feats_a), len(feats_b))
    values = []
    for _ in range(num_subsets):
        x = feats_a[rng.choice(len(feats_a), m, replace=False)]
        y = feats_b[rng.choice(len(feats_b), m, replace=False)]
        kxx, kyy, kxy = _poly_kernel(x, x), _poly_kernel(y, y), _poly_kernel(x, y)
        mmd2 = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
                + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                - 2.0 * kxy.mean())
        values.append(mmd2)
    return float(np.mean(values)), float(np.std(values))


def compute_fid_kid(real_images, generated_images, real_range="uint8", generated_range="[-1,1]",
                    weights="imagenet", batch_size=50, **kid_kwargs):
    """Convenience wrapper: images in -> {'fid', 'kid_mean', 'kid_std', 'n_real', 'n_generated'}."""
    fr = inception_features(real_images, real_range, batch_size, weights)
    fg = inception_features(generated_images, generated_range, batch_size, weights)
    kid_mean, kid_std = kid_from_features(fr, fg, **kid_kwargs)
    return {"fid": fid_from_features(fr, fg), "kid_mean": kid_mean, "kid_std": kid_std,
            "n_real": len(fr), "n_generated": len(fg)}
