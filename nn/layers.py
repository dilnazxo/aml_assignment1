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
class BatchNorm1d:
    def __init__(self, features, eps=1e-5, momentum=0.1):
        self.gamma = Param(np.ones(features))
        self.beta = Param(np.zeros(features))
        self.running_mean = np.zeros(features)
        self.running_var = np.ones(features)
        self.eps = eps
        self.momentum = momentum
        self.training = True

    def forward(self, x):
        if self.training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)

            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mean
            self.running_var = (1 - m) * self.running_var + m * var
        else:
            mean = self.running_mean
            var = self.running_var

        self.std = np.sqrt(var + self.eps)
        self.x_hat = (x - mean) / self.std

        return self.gamma.value * self.x_hat + self.beta.value

    def backward(self, g):
        self.gamma.grad += (g * self.x_hat).sum(axis=0)
        self.beta.grad += g.sum(axis=0)

        dx = g * self.gamma.value / self.std

        if self.training:
            dx = dx - dx.mean(axis=0) - self.x_hat * (
                dx * self.x_hat
            ).mean(axis=0)

        return dx

    def parameters(self):
        return [self.gamma, self.beta]
class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, g):
        return g.reshape(self.shape)

    def parameters(self):
        return []