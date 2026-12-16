import torch
from src.feed_forward import FeedForward

x = torch.randn(1, 7, 512)

ffn = FeedForward(512, 2048)
output = ffn(x)

assert output.shape == x.shape
assert torch.isfinite(output).all()

print(output.shape)