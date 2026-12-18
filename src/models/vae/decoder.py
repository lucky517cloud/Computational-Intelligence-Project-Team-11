"""VAE decoder: latent vector z -> image.

Input : z of shape (N, latent_dim)
Output: (N, 64, 64, 3), NHWC, pixel range [-1, 1] (tanh output)
"""
from tensorflow import keras
from tensorflow.keras import layers


def build_decoder(latent_dim=128, filters=(256, 128, 64, 32), name="decoder"):
    """Mirror of the encoder: dense -> 4x4xC -> four stride-2 transposed convs."""
    inputs = keras.Input(shape=(latent_dim,), name="z")
    x = layers.Dense(4 * 4 * filters[0], name="dense")(inputs)
    x = layers.ReLU(name="dense_relu")(x)
    x = layers.Reshape((4, 4, filters[0]), name="reshape")(x)
    # 4 -> 8 -> 16 -> 32 using the remaining filter sizes
    for i, f in enumerate(filters[1:]):
        x = layers.Conv2DTranspose(f, 3, strides=2, padding="same", name=f"deconv{i + 1}")(x)
        x = layers.ReLU(name=f"deconv_relu{i + 1}")(x)
    # 32 -> 64, output layer; tanh matches the [-1, 1] range
    outputs = layers.Conv2DTranspose(3, 3, strides=2, padding="same",
                                     activation="tanh", name="output")(x)
    return keras.Model(inputs, outputs, name=name)