import torch
from src.noramlization import LayerNorm

x = torch.randn(1, 7, 4)

print(x)
norm = LayerNorm(4)
print(norm(x))