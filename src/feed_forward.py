import torch
from torch import nn

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.weights1 = nn.Parameter(torch.randn(d_model, d_ff) * .02)
        self.biases1 = nn.Parameter(torch.zeros(d_ff))
        self.weights2 = nn.Parameter(torch.randn(d_ff, d_model) * .02)
        self.biases2 = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor):
        y = x @ self.weights1 + self.biases1
        r = torch.relu(y)
        return r @ self.weights2 + self.biases2