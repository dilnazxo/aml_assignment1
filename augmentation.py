import numpy as np


def augment(x, rng):
    n = len(x)

    brightness = rng.uniform(
        0.8, 1.2, size=(n, 1, 1, 1)
    )

    contrast = rng.uniform(
        0.8, 1.2, size=(n, 1, 1, 1)
    )

    x = (x - 0.5) * contrast + 0.5
    x = x * brightness

    padded = np.pad(
        x,
        ((0, 0), (0, 0), (2, 2), (2, 2)),
        mode="edge"
    )

    dy, dx = rng.integers(0, 5, size=2)

    x = padded[:, :, dy:dy+32, dx:dx+32]

    return np.clip(x, 0, 1)