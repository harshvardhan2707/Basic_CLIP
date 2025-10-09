import torch

def apply_absolute_positional_encoding(x, N = 10000):
    batch_size, seq_length, input_emb_dim = x.size()
    assert input_emb_dim > 1
    pos_enc = torch.zeros(seq_length, input_emb_dim, device = x.device)
    dim = torch.arange(0, input_emb_dim//2)
    dim = dim.unsqueeze(0)
    pos = torch.arange(0, seq_length)
    pos = pos.unsqueeze(1)
    cos = torch.cos(pos/(float(N)**((2*dim)/input_emb_dim)))
    sin = torch.sin(pos/(float(N)**((2*dim)/input_emb_dim)))
    pos_enc[:, 0::2] = sin
    pos_enc[:, 1::2] = cos
    x = x + pos_enc
    return x, pos_enc