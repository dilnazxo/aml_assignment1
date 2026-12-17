import numpy as np
from nn.losses import softmax_with_cross_entropy, l2_regularization


def preprocess(x):
    return x.reshape(len(x), -1).astype(np.float64) / 255


def train_epoch(model, optimizer, X, y, rng,
                batch_size=128, reg=1e-5):

    model.train()

    indices = rng.permutation(len(X))
    total_loss = 0
    correct = 0

    weights = [
        p for p in model.parameters()
        if p.value.ndim == 2
    ]

    for start in range(0, len(X), batch_size):
        idx = indices[start:start + batch_size]
        x_batch = preprocess(X[idx])
        y_batch = y[idx]

        optimizer.zero_grad()

        logits = model.forward(x_batch)
        loss, grad = softmax_with_cross_entropy(logits, y_batch)

        model.backward(grad)
        loss += l2_regularization(weights, reg)

        optimizer.step()

        total_loss += loss * len(idx)
        correct += np.sum(logits.argmax(axis=1) == y_batch)

    return total_loss / len(X), correct / len(X)


def evaluate(model, X, y, batch_size=256):
    model.eval()

    total_loss = 0
    correct = 0

    for start in range(0, len(X), batch_size):
        x_batch = preprocess(X[start:start + batch_size])
        y_batch = y[start:start + batch_size]

        logits = model.forward(x_batch)
        loss, _ = softmax_with_cross_entropy(logits, y_batch)

        total_loss += loss * len(y_batch)
        correct += np.sum(logits.argmax(axis=1) == y_batch)

    return total_loss / len(X), correct / len(X)