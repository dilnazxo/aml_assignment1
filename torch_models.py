import torch
from torch import nn

def build_torch_mlp():
    return nn.Sequential(
        nn.Linear(3072, 150),
        nn.BatchNorm1d(150),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(150, 150),
        nn.BatchNorm1d(150),
        nn.ReLU(),
        nn.Linear(150, 43)
    ).double()
def build_torch_cnn():
    layers = []
    in_channels = 3

    for channels in [32, 64, 128]:
        layers.extend([
            nn.Conv2d(in_channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.MaxPool2d(2)
        ])
        in_channels = channels

    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 43)
    )