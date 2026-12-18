import torch
import torch.nn.functional as F

def compute_loss(logits: torch.Tensor, targets: torch.Tensor):
    B, T, V = logits.shape
    logits = logits.reshape(B * T, V)
    B, T = targets.shape
    targets = targets.reshape(B * T)
    loss = F.cross_entropy(logits, targets)
    return loss
