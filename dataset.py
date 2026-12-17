import numpy as np
from torchvision.datasets import GTSRB
from pathlib import Path
from PIL import Image


def load_gtsrb(split="train"):
    dataset = GTSRB(
        root="data",
        split=split,
        download=True
    )

    x, y, tracks = [], [], []

    for (path, label), (image, _) in zip(dataset._samples, dataset):
        image = image.convert("RGB").resize(
            (32, 32), Image.Resampling.BILINEAR
        )

        x.append(np.asarray(image))
        y.append(label)

        track = Path(path).stem.split("_")[0]
        tracks.append(f"{label}_{track}")

    return np.array(x, dtype=np.uint8), np.array(y), np.array(tracks)
def track_split(tracks, val_ratio=0.2, seed=2985):
    rng = np.random.default_rng(seed)

    unique_tracks = np.unique(tracks)
    rng.shuffle(unique_tracks)

    n = int(len(unique_tracks) * val_ratio)
    val_tracks = unique_tracks[:n]

    mask = np.isin(tracks, val_tracks)

    return np.where(~mask)[0], np.where(mask)[0]