import numpy as np


def softmax_with_cross_entropy(logits, targets):
    n = logits.shape[0]

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)

    log_probs = shifted - np.log(exp.sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(n), targets].mean()

    grad = probs.copy()
    grad[np.arange(n), targets] -= 1
    grad /= n

    return loss, grad
def l2_regularization(params, reg):
    loss = 0.0

    for p in params:
        loss += 0.5 * reg * np.sum(p.value ** 2)
        p.grad += reg * p.value

    return loss