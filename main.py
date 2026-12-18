import torch
import math
from src.loss import compute_loss

logits = torch.randn(2, 4, 1000)
targets = torch.randint(0, 1000, (2, 4))

loss = compute_loss(logits, targets)

assert loss.ndim == 0
assert torch.isfinite(loss)
assert loss >= 0

print("Test 1 passed:", loss.item())

logits = torch.zeros(2, 4, 1000)
targets = torch.randint(0, 1000, (2, 4))

loss = compute_loss(logits, targets)

expected = math.log(1000)

assert abs(loss.item() - expected) < 1e-5

print("Test 2 passed:", loss.item())