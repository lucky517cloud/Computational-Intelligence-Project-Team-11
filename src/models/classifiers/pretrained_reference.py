"""ImageNet-pretrained reference network (brief, Milestone 1 section 3, "Pretrained reference").

The brief names ResNet-18 as an example, but keras.applications has no ResNet-18, so the
default here is ResNet50 (any ImageNet-1k-pretrained network is allowed). It is an UPPER
REFERENCE, not a competitor: it was pretrained on all ILSVRC-2012 training images, which
include our TRAIN and VAL images, so its VAL scores are optimistic. Compare it with the other
models on TEST only.

Input handling (state the input size in the report):
    * our images are 64 x 64 uint8 (0..255), fed to this model as float 0..255
      (NOT the [-1,1] range of our own models: these networks expect their own preprocessing);
    * the first layer resizes to `input_size` (64 = as stored, 128 or 224 = upsampled, which
      usually helps because the network was trained on 224 x 224 photos);
    * then the backbone's own preprocess_input (mean subtraction or scaling).
"""
import keras

# name -> (constructor, preprocess function)
BACKBONES = {
    "ResNet50": (keras.applications.ResNet50, keras.applications.resnet.preprocess_input),
    "MobileNetV2": (keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input),
    "EfficientNetB0": (keras.applications.EfficientNetB0, keras.applications.efficientnet.preprocess_input),
}


def build_reference(num_classes=10, input_size=128, backbone="ResNet50", weights="imagenet",
                    dropout=0.2):
    """Return a Keras model: (64, 64, 3) float 0..255 -> logits (num_classes,).

    weights="imagenet" downloads the pretrained weights (needs internet, e.g. on Colab);
    weights=None gives a randomly initialised copy, used only for code tests.
    """
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}")
    constructor, preprocess = BACKBONES[backbone]
    inputs = keras.Input(shape=(64, 64, 3), dtype="float32")
    x = keras.layers.Resizing(input_size, input_size, interpolation="bilinear")(inputs)
    x = keras.layers.Lambda(preprocess, name="backbone_preprocess")(x)
    base = constructor(include_top=False, weights=weights, pooling="avg",
                       input_shape=(input_size, input_size, 3))
    x = base(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(num_classes, name="head")(x)       # logits
    return keras.Model(inputs, outputs, name=f"reference_{backbone}")
