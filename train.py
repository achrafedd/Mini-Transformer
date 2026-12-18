import torch
from src.tokenizer import Tokenizer
from src.gpt import GPT
from src.dataset import get_batch
from src.loss import compute_loss
from pydantic import BaseModel


with open('input.txt') as f:
    data = f.read()

tokenizer = Tokenizer(data)
encoded_text = tokenizer.encode(data)

class HyperParameters(BaseModel):
    vocab_size: int = tokenizer.vocab_size
    max_seq_len: int = 32
    d_model: int = 64
    num_heads: int = 4
    d_ff: int = 256
    num_layers: int = 2

batch_size = 4
learning_rate = 0.0003
training_steps = 200

vocab = torch.tensor(encoded_text, dtype=torch.long)

hyper_parameters = HyperParameters()

model = GPT(**hyper_parameters.model_dump())
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for i in range(training_steps):
    x, y = get_batch(vocab, batch_size, hyper_parameters.max_seq_len)
    optimizer.zero_grad()
    logits = model(x)
    loss = compute_loss(logits, y)
    loss.backward()
    optimizer.step()
    if i + 1 % 20:
        print(loss.item())