import torch
import torch.nn as nn
from torchtune.modules import RotaryPositionalEmbeddings
from utils import apply_absolute_positional_encoding

class TextEncoder(nn.Module):
    def __init__(self, num_layers = 6, embedding_dim = 256, num_heads = 8, mlp_ratio = 4, vocab_size = 1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.mlp_ratio = mlp_ratio
        self.per_head_dim = embedding_dim // num_heads
        self.input_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
        # self.rope = RotaryPositionalEmbeddings(dim =  self.per_head_dim)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=num_heads, dim_feedforward=embedding_dim*mlp_ratio, activation='gelu', batch_first=True, norm_first=True)
        self.layer_norm = nn.LayerNorm(normalized_shape=embedding_dim)
        self.encoders = nn.TransformerEncoder(encoder_layer=self.encoder_layer, num_layers=num_layers, norm=self.layer_norm)
        self.final_layer_norm = nn.LayerNorm(normalized_shape=embedding_dim)
        self.final_embed = nn.Linear(self.embedding_dim, self.embedding_dim)


    def forward(self, input_ids, attention_masks):
        batch_size, seq_len = input_ids.shape
        batch = self.input_embedding(input_ids)
        batch = batch.view(batch_size, seq_len, self.num_heads, self.per_head_dim)
        # batch = self.rope(batch)
        batch = batch.view(batch_size, seq_len, self.embedding_dim)
        batch, _ = apply_absolute_positional_encoding(batch)
        # breakpoint()
        key_padding_mask = None
        if attention_masks is not None:
            key_padding_mask = (attention_masks == 0).to(attention_masks.device)
        # breakpoint()
        batch = self.encoders(batch, mask = torch.nn.Transformer.generate_square_subsequent_mask(seq_len).to(input_ids.device), src_key_padding_mask = key_padding_mask, is_causal=True)
        batch = self.final_layer_norm(batch)
        if attention_masks is not None:
            last_token = (attention_masks * torch.arange(seq_len, device = input_ids.device)).argmax(dim = 1)
        else:
            last_token = torch.full((batch_size,), seq_len - 1, device = input_ids.device)
        final_embed = self.final_embed(batch[torch.arange(batch_size, device = input_ids.device), last_token])
        return final_embed


if __name__ == "__main__":
    Model = TextEncoder()
    X = torch.randint(low=0, high=1023, size=(16, 128))#[batch_size, seq_len]
    output = Model(X, None)
    breakpoint()
