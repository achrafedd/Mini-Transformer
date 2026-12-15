import torch

t = torch.randn(5, 8)
print(t.shape)
t = t.transpose(-2, -1)
print(t)