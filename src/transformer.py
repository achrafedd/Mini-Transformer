import torch
from torch import nn

from .attention import Attention


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int):
        super().__init__()
        self.attention = Attention(d_model, num_heads)
