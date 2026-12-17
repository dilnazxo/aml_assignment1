from nn.layers import FullyConnected, BatchNorm1d, ReLU, Dropout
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