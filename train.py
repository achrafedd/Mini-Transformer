import torch
from src.tokenizer import Tokenizer
from src.gpt import GPT
from src.dataset import get_batch
from src.loss import compute_loss
from pydantic import BaseModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", device)

with open('input.txt') as f:
    data = f.read()

tokenizer = Tokenizer(data)
encoded_text = tokenizer.encode(data)

class HyperParameters(BaseModel):
    vocab_size: int = tokenizer.vocab_size
    max_seq_len: int = 128
    d_model: int = 128
    num_heads: int = 4
    d_ff: int = 512
    num_layers: int = 4

batch_size = 32
learning_rate = 0.0003
training_steps = 5000

vocab = torch.tensor(encoded_text, dtype=torch.long)

hyper_parameters = HyperParameters()

model = GPT(**hyper_parameters.model_dump()).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

def evaluate_loss(model, val_data, batch_size, seq_len):
    model.eval()
    with torch.no_grad():
        total  = 0
        for _ in range(10):
            x, y = get_batch(val_data, batch_size, seq_len)
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total += compute_loss(logits, y)
        avarage = total / 10
    model.train()
    return avarage

for i in range(training_steps):
    x, y = get_batch(vocab[:int(len(vocab) * 0.9)], batch_size, hyper_parameters.max_seq_len)
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    logits = model(x)
    loss = compute_loss(logits, y)
    loss.backward()
    optimizer.step()
    if (i + 1) % 20 == 0:
        av = evaluate_loss(
            model,
            vocab[int(len(vocab) * 0.9):],
            batch_size,
            hyper_parameters.max_seq_len
            )
        print(f"Step {i + 1} | Train loss: {loss.item()} | Val loss : {av}")

checkpoint = {
    "model": model.state_dict(),
    "config": hyper_parameters.model_dump(),
    "vocab": tokenizer.sort
}

torch.save(checkpoint, "checkpoint.pt")