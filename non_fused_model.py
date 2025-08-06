# non_fused_model.py
import torch
import torch.nn.functional as F

class NonFusedLinearReLU(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for i in range(len(dims) - 1):
            self.layers.append(torch.nn.Linear(dims[i], dims[i+1]))

    def forward(self, x):
        for layer in self.layers:
            x = F.relu(layer(x))
        return x
