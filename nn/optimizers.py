import numpy as np


class SGD:
    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocity = [
            np.zeros_like(p.value) for p in self.params
        ]

    def step(self):
        for p, v in zip(self.params, self.velocity):
            v *= self.momentum
            v += p.grad
            p.value -= self.lr * v

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()