import torch
from torch import nn

class Attention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.Wq = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.Wk = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.Wv = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.Wo = nn.Parameter(torch.randn(d_model, d_model) * 0.02)

    def forward(self, x: torch.Tensor):

        # The projection phase of Q, K and V.
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv

        # extract the batch tokens and dimensions size.
        B = x.shape[0]
        T = x.shape[1]
        D = x.shape[2]

        # Split the Vectors for multi-head attention
        Q = Q.reshape(B, T, self.num_heads, D // self.num_heads)
        K = K.reshape(B, T, self.num_heads, D // self.num_heads)
        V = V.reshape(B, T, self.num_heads, D // self.num_heads)

        # transpose swap the selectd vectors on the tansor with indecis
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Multiply the Query with the Key of all other token include the Key of the token itself
        score = Q @ K.transpose(-2, -1)
        # Normalize the score for softmax
        score = score / (D // self.num_heads) ** 0.5 

        # causal masking
        mask = torch.ones(T, T, dtype=bool, device=x.device).triu(diagonal=1)
        score = score.masked_fill(mask, float("-inf"))

        # softmax to make the tensor values from 0 to 1
        attention = torch.softmax(score, dim=-1)
        output = attention @ V
        output = output.transpose(1, 2)
        output = output.reshape(B, T, D)

        output = output @ self.Wo
        return output