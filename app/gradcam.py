"""Grad-CAM: shows which parts of a photo pushed the model towards its prediction."""
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

IMG_SIZE = 224


def _find(model, layer_type):
    return next(l for l in model.layers if isinstance(l, layer_type))


def gradcam_overlay(model, img: Image.Image, class_idx: int, strength: float = 0.65) -> Image.Image:
    """Return the photo with a warm heatmap over the regions that drove `class_idx`."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = tf.image.resize(np.asarray(img), (IMG_SIZE, IMG_SIZE)).numpy()

    # The MobileNetV2 part is a nested model; the augmentation block is a Sequential, so skip it.
    base = next(l for l in model.layers
                if isinstance(l, tf.keras.Model) and not isinstance(l, tf.keras.Sequential))
    rescale = _find(model, tf.keras.layers.Rescaling)
    gap = _find(model, tf.keras.layers.GlobalAveragePooling2D)
    dense = model.layers[-1]  # final softmax layer (dropout does nothing at prediction time)

    x = rescale(tf.convert_to_tensor(arr[None], dtype=tf.float32))
    with tf.GradientTape() as tape:
        conv = base(x, training=False)          # last feature maps, shape (1, 7, 7, 1280)
        tape.watch(conv)
        score = dense(gap(conv))[:, class_idx]  # the chosen class's probability
    grads = tape.gradient(score, conv)           # how much each feature map affects that score
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)               # scale to 0..1

    mask = Image.fromarray((cam * 255).astype("uint8")).resize(img.size, Image.BICUBIC)
    mask = mask.point(lambda v: int(v * strength))   # more opaque where the model looked most
    heat = Image.new("RGB", img.size, (255, 90, 0))
    return Image.composite(heat, img, mask)