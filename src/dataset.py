import torch

def get_batch(data: torch.Tensor, batch_size: int, seq_len: int):
    if data.shape[0] < seq_len + 1:
        raise ValueError("Data is incomplete")
    if batch_size < 0:
        raise ValueError("batch size is invalid")
    if seq_len < 0:
        raise ValueError("sequence length is invalid")
    indices = torch.randint(0, len(data) - seq_len, (batch_size,))
    x = []
    y = []
    for i in indices:
        x.append(data[i:i+seq_len])
        y.append(data[i+1:i+seq_len+1])

    X = torch.stack(x)
    Y = torch.stack(y)

    return X, Y