# fused_linear_relu_shared.py
import torch
import fused_linear_relu  # 自訂 CUDA extension

class FusedLinearReLUShared(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.weights = torch.nn.ParameterList()
        for i in range(len(dims) - 1):
            w = torch.nn.Parameter(torch.randn(dims[i], dims[i+1]))
            self.weights.append(w)

    def forward(self, x):
        for w in self.weights:
            out = torch.empty((x.size(0), w.size(1)), device=x.device)
            fused_linear_relu.forward(x, w, out)
            x = out
        return x
