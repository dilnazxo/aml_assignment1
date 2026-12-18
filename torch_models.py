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