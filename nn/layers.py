import numpy as np


class Param:
    def __init__(self, value):
        self.value = np.array(value, dtype=np.float64)
        self.grad = np.zeros_like(self.value)

    def zero_grad(self):
        self.grad.fill(0)


class FullyConnected:
    def __init__(self, in_features, out_features, rng):
        self.W = Param(
            rng.standard_normal((in_features, out_features))
            * np.sqrt(2 / in_features)
        )
        self.b = Param(np.zeros(out_features))

    def forward(self, x):
        self.x = x
        return x @ self.W.value + self.b.value

    def backward(self, g):
        self.W.grad += self.x.T @ g
        self.b.grad += g.sum(axis=0)
        return g @ self.W.value.T

    def parameters(self):
        return [self.W, self.b]
class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return np.maximum(0, x)

    def backward(self, g):
        return g * self.mask

    def parameters(self):
        return []
class Dropout:
    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.training = True

    def forward(self, x):
        if not self.training:
            self.mask = np.ones_like(x)
        else:
            self.mask = (self.rng.random(x.shape) >= self.p) / (1 - self.p)

        return x * self.mask

    def backward(self, g):
        return g * self.mask

    def parameters(self):
        return []