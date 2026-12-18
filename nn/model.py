from nn.layers import FullyConnected, BatchNorm1d, ReLU, Dropout
from nn.conv import Conv2d, MaxPool2d
from nn.layers import Flatten
class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def parameters(self):
        return [
            p for layer in self.layers
            for p in layer.parameters()
        ]

    def train(self):
        for layer in self.layers:
            layer.training = True

    def eval(self):
        for layer in self.layers:
            layer.training = False
def build_mlp(input_size, hidden_size, num_classes, rng, p=0.2):
    return Sequential([
        FullyConnected(input_size, hidden_size, rng),
        BatchNorm1d(hidden_size),
        ReLU(),
        Dropout(p, rng),
        FullyConnected(hidden_size, hidden_size, rng),
        BatchNorm1d(hidden_size),
        ReLU(),
        FullyConnected(hidden_size, num_classes, rng)
    ])
def build_cnn(rng, p=0.2):
    return Sequential([
        Conv2d(3, 16, 3, rng, stride=1, padding=1),
        ReLU(),
        MaxPool2d(2, 2),

        Conv2d(16, 32, 3, rng, padding=1),
        ReLU(),
        MaxPool2d(2, 2),

        Flatten(),
        FullyConnected(2048, 150, rng),
        BatchNorm1d(150),
        ReLU(),
        Dropout(p, rng),
        FullyConnected(150, 43, rng)
    ])