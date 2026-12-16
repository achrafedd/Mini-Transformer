import torch
from src.attention import Attention

x = torch.randn(2, 4, 8)

attention = Attention(d_model=8, num_heads=2)

output = attention(x)

assert output.shape == x.shape
assert torch.isfinite(output).all()

print(output)