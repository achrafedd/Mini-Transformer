import torch
from src.dataset import get_batch

data = torch.arange(100)

X, Y = get_batch(data, batch_size=3, seq_len=4)

print(X)
print(Y)

assert X.shape == (3, 4)
assert Y.shape == (3, 4)

assert torch.equal(X[:, 1:], Y[:, :-1])