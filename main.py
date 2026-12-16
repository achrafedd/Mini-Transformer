# import torch

# mask = torch.ones(7, 7).triu(diagonal=1) == 1
# x = torch.randn(7, 7) * .02

# print("maks")
# print(mask)
# print("=" * 50)
# print("x")
# print(x)

# print("=" * 50)
# print("masked x")

# x = x.masked_fill(mask, float("-inf"))
# print(x)

from src.attention import Attention
import torch

batch_size = 1
d_model = 512
num_heads = 8


attention = Attention(d_model, num_heads)
tokens = torch.randn(batch_size, 4, d_model)
attention(tokens)