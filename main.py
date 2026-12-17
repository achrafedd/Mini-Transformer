import torch
from src.transformer import TransformerBlock

x = torch.randn(1, 7, 512)

block = TransformerBlock(512, 8, 2048)
y = block(x)

assert y.shape == x.shape
assert torch.isfinite(y).all()

print(y.shape)