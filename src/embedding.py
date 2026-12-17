import torch
from torch import nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(vocab_size, d_model))
        self.vocab_size = vocab_size

    def forward(self, tokens_ids: torch.Tensor):
        if (tokens_ids >= self.vocab_size).any() or \
            (tokens_ids < 0).any():
            raise ValueError("The token ID is Invalid")
        return self.weights[tokens_ids]