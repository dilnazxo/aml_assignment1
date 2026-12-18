from torch import nn
import torch 

def build_relu_mlp(widths):
    layers = []
    in_features = 2

    for width in widths:
        layers.append(nn.Linear(in_features, width))
        layers.append(nn.ReLU())
        in_features = width

    layers.append(nn.Linear(in_features, 2))

    return nn.Sequential(*layers)
import numpy as np

def activation_patterns(model, x):
    patterns = []

    with torch.no_grad():
        for layer in model:
            x = layer(x)

            if isinstance(layer, nn.ReLU):
                patterns.append(x > 0)

    return torch.cat(patterns, dim=1).numpy()


def count_regions(model, grid):
    patterns = activation_patterns(model, grid)

    unique, labels = np.unique(
        patterns,
        axis=0,
        return_inverse=True
    )

    return len(unique), labels