import torch
from torch import nn

class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor):
        mean = torch.mean(x, dim=-1, keepdim=True)
        variance = torch.var(x, dim=-1, keepdim=True, correction=0)

        y = (x - mean) / torch.sqrt(variance + self.eps)
        print(y.shape)
        y2 = y * self.gamma + self.beta
        return y2