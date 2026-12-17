import torch
from torch import nn

class LMHead(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(d_model, vocab_size) * .02)

    def forward(self, x: torch.Tensor):
        logits = x @ self.weights
        return logits 