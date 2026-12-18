import torch
from src.gpt import GPT
from src.tokenizer import Tokenizer

checkpoint = torch.load(
    "checkpoint.pt",
    map_location="cpu",
    weights_only=True
)

model = GPT(**checkpoint["config"])
model.load_state_dict(checkpoint["model"])
model.eval()

tokenizer = Tokenizer("".join(checkpoint["vocab"]))

tokens = torch.tensor([tokenizer.encode("Hi, ")], dtype=torch.long)
for _ in range(20):
    with torch.no_grad():
        logits = model(tokens[:, -checkpoint["config"]["max_seq_len"]:])
        logits = logits[:, -1, :]
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        tokens = torch.cat((tokens, next_token), dim=1)
    print(tokenizer.decode(tokens[0].tolist()))