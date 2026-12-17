import torch
from src.gpt import GPT

model = GPT(
    vocab_size=1000,
    max_seq_len=128,
    d_model=128,
    num_heads=4,
    d_ff=512,
    num_layers=4
)

tokens = torch.randint(0, 1000, (2, 8))
logits = model(tokens)

print("Input:", tokens.shape)
print("Output:", logits.shape)
print("Parameters:", sum(p.numel() for p in model.parameters()))

assert logits.shape == (2, 8, 1000)
assert torch.isfinite(logits).all()

logits.mean().backward()

for name, p in model.named_parameters():
    assert p.grad is not None, name
    assert torch.isfinite(p.grad).all(), name

print("All tests passed!")