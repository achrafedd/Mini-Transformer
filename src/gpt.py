import torch
from torch import nn
from .embedding import TokenEmbedding, PositionalEmbedding
from .transformer import Transformer
from .lm_head import LMHead

class GPT(nn.Module):
    def __init__(self, vocab_size, max_seq_len, d_model, num_heads, d_ff, num_layers):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.positions = PositionalEmbedding(max_seq_len, d_model)
        self.transformer = Transformer(d_model, num_heads, d_ff, num_layers)
        self.lmhead = LMHead(d_model, vocab_size)

    def forward(self, token_ids: torch.Tensor):
        embeddings = self.embedding(token_ids)
        positions = self.positions(token_ids.shape[1])
        y = embeddings + positions
        output = self.transformer(y)
        logits = self.lmhead(output)
        return logits