# import torch

# x = torch.randn(10, 7)
# print(x)
# print(x[:2])

import torch
from src.embedding import PositionalEmbedding

pos = PositionalEmbedding(126, 10)
# works fine
try:
    output = pos(3)
    print(output)
except ValueError as e:
    print(e)


# error for negative value
try:
    output = pos(-100)
    print(output)
except ValueError as e:
    print(e)


# error for value bigger then max sequence length
try:
    output = pos(1000000)
    print(output)
except ValueError as e:
    print(e)