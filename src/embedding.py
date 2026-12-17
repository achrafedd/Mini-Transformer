import torch
from torch import nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(vocab_size, d_model))

    def forward(self, tokens_ids: torch.Tensor):
        return self.weights[tokens_ids]