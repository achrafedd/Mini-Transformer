# import torch

# x = torch.randn(5, 10)

# ids = torch.tensor([0, 2])
# print(x)
# print(x[ids])

import torch
from src.embedding import TokenEmbedding

embd = TokenEmbedding(10, 5)
ids = torch.tensor([-3, 4, 5])
output = embd(ids)
print(output)