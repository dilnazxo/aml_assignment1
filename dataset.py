import numpy as np
from torchvision.datasets import GTSRB
from PIL import Image


def load_gtsrb(split="train"):
    dataset = GTSRB(
        root="data",
        split=split,
        download=True
    )

    x = []
    y = []

    for image, label in dataset:
        image = image.convert("RGB").resize(
            (32, 32), Image.Resampling.BILINEAR
        )
        x.append(np.asarray(image))
        y.append(label)

    return np.array(x, dtype=np.uint8), np.array(y)