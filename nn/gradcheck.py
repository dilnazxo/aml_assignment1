import numpy as np


def numerical_gradient(f, x, eps=1e-5):
    grad = np.zeros_like(x)

    for idx in np.ndindex(x.shape):
        old = x[idx]

        x[idx] = old + eps
        positive = f()

        x[idx] = old - eps
        negative = f()

        x[idx] = old

        grad[idx] = (positive - negative) / (2 * eps)

    return grad


def check_gradient(name, analytical, numerical):
    denominator = np.abs(analytical) + np.abs(numerical)
    mask = denominator > 1e-7

    error = np.max(
        np.abs(analytical[mask] - numerical[mask])
        / denominator[mask]
    ) if mask.any() else 0.0

    passed = (
        error < 1e-5
        and np.allclose(analytical[~mask], numerical[~mask], atol=1e-7)
    )

    print(f"{name}: {error:.2e} | {'PASS' if passed else 'FAIL'}")

    assert passed