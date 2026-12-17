# import torch

# x = torch.randn(5, 10)

# ids = torch.tensor([0, 2])
# print(x)
# print(x[ids])

import torch
from src.embedding import TokenEmbedding

embd = TokenEmbedding(10, 5)
# error for negative value
try:
    ids1 = torch.tensor([-3, 4, 5])
    output = embd(ids1)
    print(output)
except ValueError as e:
    print(e)

# error for value bigger then vocab size
try:
    ids2 = torch.tensor([4, 5, 20])
    output = embd(ids2)
    print(output)
except ValueError as e:
    print(e)


# works fine
try:
    ids1 = torch.tensor([3, 4, 5])
    output = embd(ids1)
    print(output)
except ValueError as e:
    print(e)