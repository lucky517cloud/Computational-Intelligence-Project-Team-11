"""VAE encoder: image -> (mean, log_var).

Input : (N, 64, 64, 3), NHWC, pixel range [-1, 1]   (ICD data contract)
Output: mean and log_var, each (N, latent_dim)

Kept in its own file so Member 3 (latent analysis, probes) and Member 4
(fine-tuning) can import the encoder without the decoder or the loss.
"""
from tensorflow import keras
from tensorflow.keras import layers


def build_encoder(latent_dim=128, filters=(32, 64, 128, 256), name="encoder"):
    """Four stride-2 convs: 64 -> 32 -> 16 -> 8 -> 4, then two dense heads."""
    inputs = keras.Input(shape=(64, 64, 3), name="image")
    x = inputs
    for i, f in enumerate(filters):
        x = layers.Conv2D(f, 3, strides=2, padding="same", name=f"conv{i + 1}")(x)
        x = layers.ReLU(name=f"relu{i + 1}")(x)
    x = layers.Flatten(name="flatten")(x)
    mean = layers.Dense(latent_dim, name="z_mean")(x)
    log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    return keras.Model(inputs, [mean, log_var], name=name)