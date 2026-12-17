import numpy as np
from nn.layers import Param
from numpy.lib.stride_tricks import sliding_window_view


def im2col(x, k, stride, padding):
    x = np.pad(
        x,
        ((0, 0), (0, 0),
         (padding, padding), (padding, padding))
    )

    windows = sliding_window_view(x, (k, k), axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride]

    n, c, h, w, _, _ = windows.shape

    cols = windows.transpose(0, 2, 3, 1, 4, 5)
    cols = cols.reshape(n * h * w, c * k * k)

    return cols, h, w


def col2im(cols, shape, k, stride, padding, h, w):
    n, c, height, width = shape

    dx = np.zeros(
        (n, c, height + 2 * padding, width + 2 * padding),
        dtype=cols.dtype
    )

    cols = cols.reshape(n, h, w, c, k, k)
    cols = cols.transpose(0, 3, 1, 2, 4, 5)

    for i in range(k):
        for j in range(k):
            dx[:, :, i:i+h*stride:stride,
                     j:j+w*stride:stride] += cols[:, :, :, :, i, j]

    return dx[:, :, padding:padding+height, padding:padding+width]
class Conv2d:
    def __init__(self, in_channels, out_channels,
                 kernel_size, rng, stride=1, padding=0):

        self.k = kernel_size
        self.stride = stride
        self.padding = padding

        self.W = Param(
            rng.normal(size=(
                out_channels, in_channels, self.k, self.k
            )) * np.sqrt(2 / (in_channels * self.k ** 2))
        )

        self.b = Param(np.zeros(out_channels))

    def forward(self, x):
        self.shape = x.shape

        self.cols, self.h, self.w = im2col(
            x, self.k, self.stride, self.padding
        )

        weights = self.W.value.reshape(len(self.b.value), -1)

        z = self.cols @ weights.T + self.b.value

        return z.reshape(
            len(x), self.h, self.w, -1
        ).transpose(0, 3, 1, 2)

    def backward(self, g):
        g = g.transpose(0, 2, 3, 1)
        g = g.reshape(-1, len(self.b.value))

        weights = self.W.value.reshape(len(self.b.value), -1)

        self.W.grad += (g.T @ self.cols).reshape(self.W.value.shape)
        self.b.grad += g.sum(axis=0)

        dcols = g @ weights

        return col2im(
            dcols, self.shape, self.k,
            self.stride, self.padding, self.h, self.w
        )

    def parameters(self):
        return [self.W, self.b]
class MaxPool2d:
    def __init__(self, kernel_size=2, stride=2):
        self.k = kernel_size
        self.stride = stride

    def forward(self, x):
        self.shape = x.shape
        n, c, h, w = x.shape

        cols, self.h, self.w = im2col(
            x.reshape(n * c, 1, h, w),
            self.k, self.stride, 0
        )

        self.indices = cols.argmax(axis=1)

        return cols.max(axis=1).reshape(
            n, c, self.h, self.w
        )

    def backward(self, g):
        n, c, h, w = self.shape

        dcols = np.zeros((g.size, self.k ** 2))
        dcols[np.arange(g.size), self.indices] = g.ravel()

        return col2im(
            dcols, (n * c, 1, h, w),
            self.k, self.stride, 0,
            self.h, self.w
        ).reshape(self.shape)

    def parameters(self):
        return []