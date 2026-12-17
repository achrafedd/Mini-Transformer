import torch
from torch import nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(vocab_size, d_model) * .02)
        self.vocab_size = vocab_size

    def forward(self, tokens_ids: torch.Tensor):
        if (tokens_ids >= self.vocab_size).any() or \
            (tokens_ids < 0).any():
            raise ValueError("The token ID is Invalid")
        return self.weights[tokens_ids]

class PositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        self.positions = nn.Parameter(torch.randn(max_seq_len, d_model) * .02)
        self.max_seq_len = max_seq_len

    def forward(self, T: int):
        if T > self.max_seq_len or T < 0:
            raise ValueError("The T is Invalid")
        return self.positions[:T]